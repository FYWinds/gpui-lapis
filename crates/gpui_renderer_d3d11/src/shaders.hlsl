cbuffer GlobalParams: register(b0) {
    float4 gamma_ratios;
    float2 global_viewport_size;
    float grayscale_enhanced_contrast;
    float subpixel_enhanced_contrast;
    uint is_bgr;
    float depth_scale;
    // Where the render target starts in window coordinates.
    float2 global_origin;
};

cbuffer BatchParams: register(b1) {
    uint batch_start_index;
    uint3 batch_pad;
};

Texture2D<float4> t_sprite: register(t0);
SamplerState s_sprite: register(s0);

struct SubpixelSpriteFragmentOutput {
    float4 foreground : SV_Target0;
    float4 alpha : SV_Target1;
};

struct Bounds {
    float2 origin;
    float2 size;
};

struct Corners {
    float top_left;
    float top_right;
    float bottom_right;
    float bottom_left;
};

struct Edges {
    float top;
    float right;
    float bottom;
    float left;
};

struct Hsla {
    float h;
    float s;
    float l;
    float a;
};

struct LinearColorStop {
    Hsla color;
    float percentage;
};

struct Background {
    // 0u is Solid
    // 1u is LinearGradient
    // 2u is PatternSlash
    uint tag;
    // 0u is sRGB color
    // 1u is Oklab color
    uint color_space;
    Hsla solid;
    float gradient_angle_or_pattern_height;
    LinearColorStop colors[2];
    uint pad;
};

struct PreparedBackground {
    nointerpolation float4 color0: COLOR1;
    nointerpolation float4 color1: COLOR2;
    nointerpolation uint tag: TEXCOORD2;
};

struct AtlasTextureId {
    uint index;
    uint kind;
};

struct AtlasBounds {
    int2 origin;
    int2 size;
};

struct AtlasTile {
    AtlasTextureId texture_id;
    uint tile_id;
    uint padding;
    AtlasBounds bounds;
};

struct TransformationMatrix {
    float2x2 rotation_scale;
    float2 translation;
};

static const float M_PI_F = 3.141592653f;
static const float3 GRAYSCALE_FACTORS = float3(0.2126f, 0.7152f, 0.0722f);

static const uint SIMPLE_PRIMITIVE_FLAG = 1u << 31;

float4 to_device_position_impl(float2 position) {
    float2 device_position = (position - global_origin) / global_viewport_size * float2(2.0, -2.0) + float2(-1.0, 1.0);
    return float4(device_position, 0., 1.);
}

// A fragment's position in window coordinates.
float2 scene_position(float4 position) {
    return position.xy + global_origin;
}

float4 to_device_position(float2 unit_vertex, Bounds bounds) {
    float2 position = unit_vertex * bounds.size + bounds.origin;
    return to_device_position_impl(position);
}

float quad_depth(uint quad_id) {
    return saturate(float(quad_id + 1u) * depth_scale);
}

static const float4 CULLED_POSITION = float4(0.0, 0.0, 0.0, 1.0);

float4 distance_from_clip_rect_impl(float2 position, Bounds clip_bounds) {
    float2 tl = position - clip_bounds.origin;
    float2 br = clip_bounds.origin + clip_bounds.size - position;
    return float4(tl.x, br.x, tl.y, br.y);
}

float4 distance_from_clip_rect_transformed(float2 unit_vertex, Bounds bounds, Bounds clip_bounds, TransformationMatrix transformation) {
    float2 position = unit_vertex * bounds.size + bounds.origin;
    float2 transformed = mul(position, transformation.rotation_scale) + transformation.translation;
    return distance_from_clip_rect_impl(transformed, clip_bounds);
}

struct ClippedVertex {
    float2 position;
    // The corner as a fraction of the original bounds.
    float2 unit_vertex;
};

ClippedVertex clip_to_mask(float2 unit_vertex, Bounds bounds, Bounds mask) {
    float2 origin = max(bounds.origin, mask.origin);
    float2 corner = min(bounds.origin + bounds.size, mask.origin + mask.size);
    float2 size = max(corner - origin, float2(0.0, 0.0));

    ClippedVertex result;
    result.position = origin + unit_vertex * size;
    result.unit_vertex = (result.position - bounds.origin) / bounds.size;
    return result;
}

// Convert linear RGB to sRGB
float3 linear_to_srgb(float3 color) {
    return pow(color, float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));
}

// Convert sRGB to linear RGB
float3 srgb_to_linear(float3 color) {
    return pow(color, float3(2.2, 2.2, 2.2));
}

/// Hsla to sRGB conversion.
float4 hsla_to_rgba(Hsla hsla) {
    float h = hsla.h * 6.0; // Now, it's an angle but scaled in [0, 6) range
    float s = hsla.s;
    float l = hsla.l;
    float a = hsla.a;

    float c = (1.0 - abs(2.0 * l - 1.0)) * s;
    float x = c * (1.0 - abs(fmod(h, 2.0) - 1.0));
    float m = l - c / 2.0;

    float r = 0.0;
    float g = 0.0;
    float b = 0.0;

    if (h >= 0.0 && h < 1.0) {
        r = c;
        g = x;
        b = 0.0;
    } else if (h >= 1.0 && h < 2.0) {
        r = x;
        g = c;
        b = 0.0;
    } else if (h >= 2.0 && h < 3.0) {
        r = 0.0;
        g = c;
        b = x;
    } else if (h >= 3.0 && h < 4.0) {
        r = 0.0;
        g = x;
        b = c;
    } else if (h >= 4.0 && h < 5.0) {
        r = x;
        g = 0.0;
        b = c;
    } else {
        r = c;
        g = 0.0;
        b = x;
    }

    float4 rgba;
    rgba.x = (r + m);
    rgba.y = (g + m);
    rgba.z = (b + m);
    rgba.w = a;
    return rgba;
}

// Converts a sRGB color to the Oklab color space.
// Reference: https://bottosson.github.io/posts/oklab/#converting-from-linear-srgb-to-oklab
float4 srgb_to_oklab(float4 color) {
    // Convert non-linear sRGB to linear sRGB
    color = float4(srgb_to_linear(color.rgb), color.a);

    float l = 0.4122214708 * color.r + 0.5363325363 * color.g + 0.0514459929 * color.b;
    float m = 0.2119034982 * color.r + 0.6806995451 * color.g + 0.1073969566 * color.b;
    float s = 0.0883024619 * color.r + 0.2817188376 * color.g + 0.6299787005 * color.b;

    float l_ = pow(l, 1.0/3.0);
    float m_ = pow(m, 1.0/3.0);
    float s_ = pow(s, 1.0/3.0);

    return float4(
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
        color.a
    );
}

// Converts an Oklab color to the sRGB color space.
float4 oklab_to_srgb(float4 color) {
    float l_ = color.r + 0.3963377774 * color.g + 0.2158037573 * color.b;
    float m_ = color.r - 0.1055613458 * color.g - 0.0638541728 * color.b;
    float s_ = color.r - 0.0894841775 * color.g - 1.2914855480 * color.b;

    float l = l_ * l_ * l_;
    float m = m_ * m_ * m_;
    float s = s_ * s_ * s_;

    float3 linear_rgb = float3(
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    );

    // Convert linear sRGB to non-linear sRGB
    return float4(linear_to_srgb(linear_rgb), color.a);
}

float4 over(float4 below, float4 above) {
    float alpha = above.a + below.a * (1.0 - above.a);
    float3 premultiplied = above.rgb * above.a + below.rgb * below.a * (1.0 - above.a);
    return float4(premultiplied / (alpha == 0.0 ? 1.0 : alpha), alpha);
}

float2 to_tile_position(float2 unit_vertex, AtlasTile tile) {
    float2 atlas_size;
    t_sprite.GetDimensions(atlas_size.x, atlas_size.y);
    return (float2(tile.bounds.origin) + unit_vertex * float2(tile.bounds.size)) / atlas_size;
}

// Selects corner radius based on quadrant.
float pick_corner_radius(float2 center_to_point, Corners corner_radii) {
    if (center_to_point.x < 0.) {
        if (center_to_point.y < 0.) {
            return corner_radii.top_left;
        } else {
            return corner_radii.bottom_left;
        }
    } else {
        if (center_to_point.y < 0.) {
            return corner_radii.top_right;
        } else {
            return corner_radii.bottom_right;
        }
    }
}

float4 to_device_position_transformed(float2 unit_vertex, Bounds bounds,
                                      TransformationMatrix transformation) {
    float2 position = unit_vertex * bounds.size + bounds.origin;
    float2 transformed = mul(position, transformation.rotation_scale) + transformation.translation;
    float2 device_position = (transformed - global_origin) / global_viewport_size * float2(2.0, -2.0) + float2(-1.0, 1.0);
    return float4(device_position, 0.0, 1.0);
}

// Implementation of quad signed distance field
float quad_sdf_impl(float2 corner_center_to_point, float corner_radius) {
    if (corner_radius == 0.0) {
        // Fast path for unrounded corners
        return max(corner_center_to_point.x, corner_center_to_point.y);
    } else {
        // Signed distance of the point from a quad that is inset by corner_radius
        // It is negative inside this quad, and positive outside
        float signed_distance_to_inset_quad =
            // 0 inside the inset quad, and positive outside
            length(max(float2(0.0, 0.0), corner_center_to_point)) +
            // 0 outside the inset quad, and negative inside
            min(0.0, max(corner_center_to_point.x, corner_center_to_point.y));

        return signed_distance_to_inset_quad - corner_radius;
    }
}

float quad_sdf(float2 pt, Bounds bounds, Corners corner_radii) {
    float2 half_size = bounds.size / 2.;
    float2 center = bounds.origin + half_size;
    float2 center_to_point = pt - center;
    float corner_radius = pick_corner_radius(center_to_point, corner_radii);
    float2 corner_to_point = abs(center_to_point) - half_size;
    float2 corner_center_to_point = corner_to_point + corner_radius;
    return quad_sdf_impl(corner_center_to_point, corner_radius);
}

PreparedBackground prepare_background(Background background) {
    PreparedBackground output;
    output.tag = background.tag;
    output.color1 = float4(0.0, 0.0, 0.0, 0.0);

    if (background.tag == 1) {
        output.color0 = hsla_to_rgba(background.colors[0].color);
        output.color1 = hsla_to_rgba(background.colors[1].color);
        // Interpolating in Oklab means converting the endpoints once rather
        // than at every stop evaluation.
        if (background.color_space == 1) {
            output.color0 = srgb_to_oklab(output.color0);
            output.color1 = srgb_to_oklab(output.color1);
        }
    } else {
        output.color0 = hsla_to_rgba(background.solid);
    }

    return output;
}

// Ordered (Bayer 4x4) dither threshold, remapped to [-1, +1].
float dither_offset(float2 position) {
    uint2 cell = uint2(position) & 3u;
    uint z = cell.x ^ cell.y;
    uint threshold = ((z & 1u) << 3)
        | ((cell.y & 1u) << 2)
        | (z & 2u)
        | ((cell.y & 2u) >> 1);
    return (float(threshold) + 0.5) * (1.0 / 8.0) - 1.0;
}

float4 background_color(PreparedBackground prepared, Background background, Bounds bounds,
                        float2 position) {
    float4 color = prepared.color0;
    if (prepared.tag == 0u) {
        return color;
    }

    switch (prepared.tag) {
        case 1: {
            // -90 degrees to match the CSS gradient angle.
            float radians = (fmod(background.gradient_angle_or_pattern_height, 360.0) - 90.0)
                * (M_PI_F / 180.0);
            float2 direction = float2(cos(radians), sin(radians));

            // Expand the short side to be the same as the long side
            if (bounds.size.x > bounds.size.y) {
                direction.y *= bounds.size.y / bounds.size.x;
            } else {
                direction.x *= bounds.size.x / bounds.size.y;
            }

            float extent = abs(direction.x) > abs(direction.y)
                ? bounds.size.x
                : bounds.size.y;
            float direction_length = length(direction);
            float span = background.colors[1].percentage - background.colors[0].percentage;
            // The half-extent term is exactly half of `extent`, so the
            // position-independent part reduces to this.
            float offset = 0.5 - background.colors[0].percentage;

            // t = dot(position - center, gradient.xy) + gradient.z
            float3 gradient = float3(0.0, 0.0, 0.0);
            if (direction_length != 0.0 && extent != 0.0) {
                if (span == 0.0) {
                    const float STEP = 1e30;
                    gradient = float3(direction / (direction_length * extent) * STEP, offset * STEP);
                } else {
                    gradient = float3(direction / (direction_length * extent * span), offset / span);
                }
            }
            float2 center = bounds.origin + bounds.size * 0.5;
            float t = saturate(dot(position - center, gradient.xy) + gradient.z);
            color = lerp(prepared.color0, prepared.color1, t);
            if (background.color_space == 1) {
                color = oklab_to_srgb(color);
            }

            // Dither to reduce banding in gradients (especially dark/alpha).
            float dither = dither_offset(position);
            color.rgb += dither * 1.0 / 255.0;
            color.a   += dither * 1.5 / 255.0;
            break;
        }
        case 2: {
            float pattern_height_encoded = background.gradient_angle_or_pattern_height;
            float pattern_width = (pattern_height_encoded / 65535.0) / 255.0;
            float pattern_interval = fmod(pattern_height_encoded, 65535.0) / 255.0;
            float pattern_height = pattern_width + pattern_interval;
            // Only the rotated x coordinate is used, and a row-vector multiply
            // by the rotation reduces it to dot(v, float2(cos a, sin a)).
            float stripe_angle = M_PI_F / 4.0;
            float2 stripe_direction = float2(cos(stripe_angle), sin(stripe_angle));
            float pattern_period = pattern_height * sin(stripe_angle);
            float threshold = pattern_period * (pattern_width / pattern_height) / 2.0;
            float pattern = fmod(dot(position - bounds.origin, stripe_direction), pattern_period);
            float distance = min(pattern, pattern_period - pattern) - threshold;
            color.a *= saturate(0.5 - distance);
            break;
        }
        case 3: {
            // checkerboard
            float cell_size = background.gradient_angle_or_pattern_height;
            float2 relative_position = position - bounds.origin;
            float x_index = floor(relative_position.x / cell_size);
            float y_index = floor(relative_position.y / cell_size);
            color.a *= saturate((x_index + y_index) % 2.0);
            break;
        }
    }

    return color;
}

// Returns the dash velocity of a corner given the dash velocity of the two
// sides, by returning the slower velocity (larger dashes).
//
// Since 0 is used for dash velocity when the border width is 0 (instead of
// +inf), this returns the other dash velocity in that case.
//
// An alternative to this might be to appropriately interpolate the dash
// velocity around the corner, but that seems overcomplicated.
float corner_dash_velocity(float dv1, float dv2) {
    if (dv1 == 0.0) {
        return dv2;
    } else if (dv2 == 0.0) {
        return dv1;
    } else {
        return min(dv1, dv2);
    }
}

// Returns alpha used to render antialiased dashes.
// `t` is within the dash when `fmod(t, period) < length`.
float dash_alpha(
    float t, float period, float length, float dash_velocity,
    float antialias_threshold
) {
    float half_period = period / 2.0;
    float half_length = length / 2.0;
    // Value in [-half_period, half_period]
    // The dash is in [-half_length, half_length]
    float centered = fmod(t + half_period - half_length, period) - half_period;
    // Signed distance for the dash, negative values are inside the dash
    float signed_distance = abs(centered) - half_length;
    // Antialiased alpha based on the signed distance
    return saturate(antialias_threshold - signed_distance / dash_velocity);
}

// This approximates distance to the nearest point to a quarter ellipse in a way
// that is sufficient for anti-aliasing when the ellipse is not very eccentric.
// The components of `point` are expected to be positive.
//
// Negative on the outside and positive on the inside.
float quarter_ellipse_sdf(float2 pt, float2 radii) {
    // Scale the space to treat the ellipse like a unit circle
    float2 circle_vec = pt / radii;
    float unit_circle_sdf = length(circle_vec) - 1.0;
    // Approximate up-scaling of the length by using the average of the radii.
    //
    // TODO: A better solution would be to use the gradient of the implicit
    // function for an ellipse to approximate a scaling factor.
    return unit_circle_sdf * (radii.x + radii.y) * -0.5;
}

/*
**
**              Quads
**
*/

struct Quad {
    uint order;
    uint border_style;
    Bounds bounds;
    Bounds content_mask;
    Background background;
    Hsla border_color;
    Corners corner_radii;
    Edges border_widths;
};

bool has_rounded_corners(Corners corner_radii) {
    return corner_radii.top_left != 0.0
        || corner_radii.top_right != 0.0
        || corner_radii.bottom_right != 0.0
        || corner_radii.bottom_left != 0.0;
}

bool has_border(Edges border_widths) {
    return border_widths.top != 0.0
        || border_widths.right != 0.0
        || border_widths.bottom != 0.0
        || border_widths.left != 0.0;
}

bool is_shaped(Quad quad) {
    return has_rounded_corners(quad.corner_radii) || has_border(quad.border_widths);
}

struct QuadFragmentInput {
    nointerpolation uint quad_id: TEXCOORD0;
    float4 position: SV_Position;
    nointerpolation float4 border_color: COLOR0;
    PreparedBackground background;
};

// Opaque rectangles are drawn by the opaque pass instead of the quad pass.
bool is_opaque_rectangle(Quad quad) {
    return quad.background.tag == 0u
        && quad.background.solid.a >= 1.0
        && !has_rounded_corners(quad.corner_radii)
        && !has_border(quad.border_widths);
}

StructuredBuffer<Quad> quads: register(t1);

QuadFragmentInput quad_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    uint quad_id = batch_start_index + instance_id;
    Quad quad = quads[quad_id];

    if (is_opaque_rectangle(quad)) {
        QuadFragmentInput culled = (QuadFragmentInput)0;
        culled.position = CULLED_POSITION;
        return culled;
    }

    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    ClippedVertex vertex = clip_to_mask(unit_vertex, quad.bounds, quad.content_mask);
    float4 device_position = to_device_position_impl(vertex.position);

    float4 border_color = hsla_to_rgba(quad.border_color);

    QuadFragmentInput output;
    output.position = device_position;
    output.position.z = quad_depth(quad_id);
    output.border_color = border_color;
    bool simple = !is_shaped(quad) && quad.background.tag == 0u;
    output.quad_id = quad_id | (simple ? SIMPLE_PRIMITIVE_FLAG : 0u);
    output.background = prepare_background(quad.background);
    return output;
}

float4 quad_fragment(QuadFragmentInput input): SV_Target {
    if ((input.quad_id & SIMPLE_PRIMITIVE_FLAG) != 0u) {
        return input.background.color0;
    }

    Quad quad = quads[input.quad_id];
    float4 background =
        background_color(input.background, quad.background, quad.bounds, scene_position(input.position));
    bool unrounded = !has_rounded_corners(quad.corner_radii);

    float2 size = quad.bounds.size;
    float2 half_size = size / 2.;
    float2 the_point = scene_position(input.position) - quad.bounds.origin;
    float2 center_to_point = the_point - half_size;

    // Signed distance field threshold for inclusion of pixels. 0.5 is the
    // minimum distance between the center of the pixel and the edge.
    const float antialias_threshold = 0.5;

    // Radius of the nearest corner
    float corner_radius = pick_corner_radius(center_to_point, quad.corner_radii);

    float2 border = float2(
        center_to_point.x < 0.0 ? quad.border_widths.left : quad.border_widths.right,
        center_to_point.y < 0.0 ? quad.border_widths.top : quad.border_widths.bottom
    );

    // 0-width borders are reduced so that `inner_sdf >= antialias_threshold`.
    // The purpose of this is to not draw antialiasing pixels in this case.
    float2 reduced_border = float2(
        border.x == 0.0 ? -antialias_threshold : border.x,
        border.y == 0.0 ? -antialias_threshold : border.y
    );

    // Vector from the corner of the quad bounds to the point, after mirroring
    // the point into the bottom right quadrant. Both components are <= 0.
    float2 corner_to_point = abs(center_to_point) - half_size;

    // Vector from the point to the center of the rounded corner's circle, also
    // mirrored into bottom right quadrant.
    float2 corner_center_to_point = corner_to_point + corner_radius;

    // Whether the nearest point on the border is rounded
    bool is_near_rounded_corner =
        corner_center_to_point.x >= 0.0 &&
        corner_center_to_point.y >= 0.0;

    // Vector from straight border inner corner to point.
    //
    // 0-width borders are turned into width -1 so that inner_sdf is > 1.0 near
    // the border. Without this, antialiasing pixels would be drawn.
    float2 straight_border_inner_corner_to_point = corner_to_point + reduced_border;

    // Whether the point is beyond the inner edge of the straight border
    bool is_beyond_inner_straight_border =
        straight_border_inner_corner_to_point.x > 0.0 ||
        straight_border_inner_corner_to_point.y > 0.0;

    // Whether the point is far enough inside the quad, such that the pixels are
    // not affected by the straight border.
    bool is_within_inner_straight_border =
        straight_border_inner_corner_to_point.x < -antialias_threshold &&
        straight_border_inner_corner_to_point.y < -antialias_threshold;

    // Fast path for points that must be part of the background
    if (is_within_inner_straight_border && !is_near_rounded_corner) {
        return background;
    }

    // Signed distance of the point to the outside edge of the quad's border
    float outer_sdf = quad_sdf_impl(corner_center_to_point, corner_radius);

    // Approximate signed distance of the point to the inside edge of the quad's
    // border. It is negative outside this edge (within the border), and
    // positive inside.
    //
    // This is not always an accurate signed distance:
    // * The rounded portions with varying border width use an approximation of
    //   nearest-point-on-ellipse.
    // * When it is quickly known to be outside the edge, -1.0 is used.
    float inner_sdf = 0.0;
    if (corner_center_to_point.x <= 0.0 || corner_center_to_point.y <= 0.0) {
        // Fast paths for straight borders
        inner_sdf = -max(straight_border_inner_corner_to_point.x,
                        straight_border_inner_corner_to_point.y);
    } else if (is_beyond_inner_straight_border) {
        // Fast path for points that must be outside the inner edge
        inner_sdf = -1.0;
    } else if (reduced_border.x == reduced_border.y) {
        // Fast path for circular inner edge.
        inner_sdf = -(outer_sdf + reduced_border.x);
    } else {
        float2 ellipse_radii = max(float2(0.0, 0.0), float2(corner_radius, corner_radius) - reduced_border);
        inner_sdf = quarter_ellipse_sdf(corner_center_to_point, ellipse_radii);
    }

    // Negative when inside the border
    float border_sdf = max(inner_sdf, outer_sdf);

    float4 color = background;
    if (border_sdf < antialias_threshold) {
        float4 border_color = input.border_color;
        // Dashed border logic when border_style == 1
        if (quad.border_style == 1) {
            // Position along the perimeter in "dash space", where each dash
            // period has length 1
            float t = 0.0;

            // Total number of dash periods, so that the dash spacing can be
            // adjusted to evenly divide it
            float max_t = 0.0;

            // Border width is proportional to dash size. This is the behavior
            // used by browsers, but also avoids dashes from different segments
            // overlapping when dash size is smaller than the border width.
            //
            // Dash pattern: (2 * border width) dash, (1 * border width) gap
            const float dash_length_per_width = 2.0;
            const float dash_gap_per_width = 1.0;
            const float dash_period_per_width = dash_length_per_width + dash_gap_per_width;

            // Since the dash size is determined by border width, the density of
            // dashes varies. Multiplying a pixel distance by this returns a
            // position in dash space - it has units (dash period / pixels). So
            // a dash velocity of (1 / 10) is 1 dash every 10 pixels.
            float dash_velocity = 0.0;

            // Dividing this by the border width gives the dash velocity
            const float dv_numerator = 1.0 / dash_period_per_width;

            if (unrounded) {
                // When corners aren't rounded, the dashes are separately laid
                // out on each straight line, rather than around the whole
                // perimeter. This way each line starts and ends with a dash.
                bool is_horizontal = corner_center_to_point.x < corner_center_to_point.y;
                // Choosing the right border width for dashed borders.
                // TODO: A better solution exists taking a look at the whole file.
                // this does not fix single dashed borders at the corners
                float2 dashed_border = float2(
                    max(quad.border_widths.bottom, quad.border_widths.top),
                    max(quad.border_widths.right, quad.border_widths.left)
                );
                float border_width = is_horizontal ? dashed_border.x : dashed_border.y;
                dash_velocity = dv_numerator / border_width;
                t = is_horizontal ? the_point.x : the_point.y;
                t *= dash_velocity;
                max_t = is_horizontal ? size.x : size.y;
                max_t *= dash_velocity;
            } else {
                // When corners are rounded, the dashes are laid out clockwise
                // around the whole perimeter.

                float r_tr = quad.corner_radii.top_right;
                float r_br = quad.corner_radii.bottom_right;
                float r_bl = quad.corner_radii.bottom_left;
                float r_tl = quad.corner_radii.top_left;

                float w_t = quad.border_widths.top;
                float w_r = quad.border_widths.right;
                float w_b = quad.border_widths.bottom;
                float w_l = quad.border_widths.left;

                // Straight side dash velocities
                float dv_t = w_t <= 0.0 ? 0.0 : dv_numerator / w_t;
                float dv_r = w_r <= 0.0 ? 0.0 : dv_numerator / w_r;
                float dv_b = w_b <= 0.0 ? 0.0 : dv_numerator / w_b;
                float dv_l = w_l <= 0.0 ? 0.0 : dv_numerator / w_l;

                // Straight side lengths in dash space
                float s_t = (size.x - r_tl - r_tr) * dv_t;
                float s_r = (size.y - r_tr - r_br) * dv_r;
                float s_b = (size.x - r_br - r_bl) * dv_b;
                float s_l = (size.y - r_bl - r_tl) * dv_l;

                float corner_dash_velocity_tr = corner_dash_velocity(dv_t, dv_r);
                float corner_dash_velocity_br = corner_dash_velocity(dv_b, dv_r);
                float corner_dash_velocity_bl = corner_dash_velocity(dv_b, dv_l);
                float corner_dash_velocity_tl = corner_dash_velocity(dv_t, dv_l);

                // Corner lengths in dash space
                float c_tr = r_tr * (M_PI_F / 2.0) * corner_dash_velocity_tr;
                float c_br = r_br * (M_PI_F / 2.0) * corner_dash_velocity_br;
                float c_bl = r_bl * (M_PI_F / 2.0) * corner_dash_velocity_bl;
                float c_tl = r_tl * (M_PI_F / 2.0) * corner_dash_velocity_tl;

                // Cumulative dash space upto each segment
                float upto_tr = s_t;
                float upto_r = upto_tr + c_tr;
                float upto_br = upto_r + s_r;
                float upto_b = upto_br + c_br;
                float upto_bl = upto_b + s_b;
                float upto_l = upto_bl + c_bl;
                float upto_tl = upto_l + s_l;
                max_t = upto_tl + c_tl;

                if (is_near_rounded_corner) {
                    float radians = atan2(corner_center_to_point.y, corner_center_to_point.x);
                    float corner_t = radians * corner_radius;

                    if (center_to_point.x >= 0.0) {
                        if (center_to_point.y < 0.0) {
                            dash_velocity = corner_dash_velocity_tr;
                            // Subtracted because radians is pi/2 to 0 when
                            // going clockwise around the top right corner,
                            // since the y axis has been flipped
                            t = upto_r - corner_t * dash_velocity;
                        } else {
                            dash_velocity = corner_dash_velocity_br;
                            // Added because radians is 0 to pi/2 when going
                            // clockwise around the bottom-right corner
                            t = upto_br + corner_t * dash_velocity;
                        }
                    } else {
                        if (center_to_point.y >= 0.0) {
                            dash_velocity = corner_dash_velocity_bl;
                            // Subtracted because radians is pi/1 to 0 when
                            // going clockwise around the bottom-left corner,
                            // since the x axis has been flipped
                            t = upto_l - corner_t * dash_velocity;
                        } else {
                            dash_velocity = corner_dash_velocity_tl;
                            // Added because radians is 0 to pi/2 when going
                            // clockwise around the top-left corner, since both
                            // axis were flipped
                            t = upto_tl + corner_t * dash_velocity;
                        }
                    }
                } else {
                    // Straight borders
                    bool is_horizontal = corner_center_to_point.x < corner_center_to_point.y;
                    if (is_horizontal) {
                        if (center_to_point.y < 0.0) {
                            dash_velocity = dv_t;
                            t = (the_point.x - r_tl) * dash_velocity;
                        } else {
                            dash_velocity = dv_b;
                            t = upto_bl - (the_point.x - r_bl) * dash_velocity;
                        }
                    } else {
                        if (center_to_point.x < 0.0) {
                            dash_velocity = dv_l;
                            t = upto_tl - (the_point.y - r_tl) * dash_velocity;
                        } else {
                            dash_velocity = dv_r;
                            t = upto_r + (the_point.y - r_tr) * dash_velocity;
                        }
                    }
                }
            }
            float dash_length = dash_length_per_width / dash_period_per_width;
            float desired_dash_gap = dash_gap_per_width / dash_period_per_width;

            // Straight borders should start and end with a dash, so max_t is
            // reduced to cause this.
            max_t -= unrounded ? dash_length : 0.0;
            if (max_t >= 1.0) {
                // Adjust dash gap to evenly divide max_t
                float dash_count = floor(max_t);
                float dash_period = max_t / dash_count;
                border_color.a *= dash_alpha(t, dash_period, dash_length, dash_velocity, antialias_threshold);
            } else if (unrounded) {
                // When there isn't enough space for the full gap between the
                // two start / end dashes of a straight border, reduce gap to
                // make them fit.
                float dash_gap = max_t - dash_length;
                if (dash_gap > 0.0) {
                    float dash_period = dash_length + dash_gap;
                    border_color.a *= dash_alpha(t, dash_period, dash_length, dash_velocity, antialias_threshold);
                }
            }
        }

        border_color.a *= saturate(antialias_threshold - inner_sdf);
        color = over(background, border_color);
    }

    return color * float4(1.0, 1.0, 1.0, saturate(antialias_threshold - outer_sdf));
}

/*
**
**              Opaque quads
**
*/

struct OpaqueQuadFragmentInput {
    float4 position: SV_Position;
    nointerpolation float4 color: COLOR0;
};

OpaqueQuadFragmentInput opaque_quad_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    uint quad_id = batch_start_index - instance_id;
    Quad quad = quads[quad_id];

    OpaqueQuadFragmentInput output;
    if (!is_opaque_rectangle(quad)) {
        output.position = CULLED_POSITION;
        output.color = float4(0.0, 0.0, 0.0, 0.0);
        return output;
    }

    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    ClippedVertex vertex = clip_to_mask(unit_vertex, quad.bounds, quad.content_mask);

    output.position = to_device_position_impl(vertex.position);
    output.position.z = quad_depth(quad_id);
    output.color = hsla_to_rgba(quad.background.solid);
    return output;
}

float4 opaque_quad_fragment(OpaqueQuadFragmentInput input): SV_Target {
    return input.color;
}

/*
**
**              Shadows
**
*/

struct Shadow {
    uint order;
    float blur_radius;
    Bounds bounds;
    Corners corner_radii;
    Bounds content_mask;
    Hsla color;
    Bounds shape_bounds;
    Corners shape_corner_radii;
    uint inset;
    uint pad; // align to 8 bytes
};

struct PreparedBlurredRoundedRect {
    nointerpolation float4 shape: TEXCOORD1;
    nointerpolation float4 r1: TEXCOORD2;
    nointerpolation float4 exponent: TEXCOORD3;
    nointerpolation float4 scale: TEXCOORD4;
};

struct ShadowFragmentInput {
    nointerpolation uint shadow_id: TEXCOORD0;
    float4 position: SV_Position;
    nointerpolation float4 color: COLOR;
    PreparedBlurredRoundedRect blur;
};

StructuredBuffer<Shadow> shadows: register(t1);

float erf7(float x) {
    x = clamp(x, -10., 10.) * (2. / sqrt(M_PI_F));
    float xx = x * x;
    x = x + (0.24295 + (0.03395 + 0.0104 * xx) * xx) * (x * xx);
    return x / sqrt(1. + x * x);
}

// Raph Levien's blurred rounded rectangle approximation, whose blur s is sigma * sqrt(2):
// https://raphlinus.github.io/graphics/2020/04/21/blurred-rounded-rects.html
PreparedBlurredRoundedRect prepare_blurred_rounded_rect(float2 size, Corners corner_radii, float sigma) {
    float s = max(sigma * sqrt(2.), 1e-6);
    float s_inv = 1. / s;
    float min_edge = min(size.x, size.y);
    float r_max = 0.5 * min_edge;
    float4 radii = float4(corner_radii.top_left, corner_radii.top_right,
                          corner_radii.bottom_right, corner_radii.bottom_left);
    float4 r0 = min(sqrt(radii * radii + 1.15 * 1.15 * s * s), r_max);
    float4 r1 = min(sqrt(radii * radii + 4. * s * s), r_max);

    float2 half_extent = 0.5 * s_inv * size;
    float delta = 1.25 * s * (exp(-half_extent.x * half_extent.x) - exp(-half_extent.y * half_extent.y));
    float2 adjusted_size = float2(size.x + min(delta, 0.), size.y - max(delta, 0.));
    float4 peak = s_inv * 0.5 * (max(adjusted_size.x, adjusted_size.y) - 0.5 * radii);

    PreparedBlurredRoundedRect output;
    output.shape = float4(0.5 * adjusted_size, s_inv, min_edge);
    output.r1 = r1;
    output.exponent = 2. * r1 / r0;
    output.scale = 0.5 * float4(erf7(peak.x), erf7(peak.y), erf7(peak.z), erf7(peak.w));
    return output;
}

float pick_corner(float2 center_to_point, float4 values) {
    Corners corners = { values.x, values.y, values.z, values.w };
    return pick_corner_radius(center_to_point, corners);
}

float blurred_rounded_rect(float2 center_to_point, PreparedBlurredRoundedRect prepared) {
    float r1 = pick_corner(center_to_point, prepared.r1);
    float exponent = pick_corner(center_to_point, prepared.exponent);
    float scale = pick_corner(center_to_point, prepared.scale);
    float s_inv = prepared.shape.z;
    float min_edge = prepared.shape.w;

    float2 p0 = abs(center_to_point) - (prepared.shape.xy - r1);
    float2 p1 = max(p0, 0.);
    float d_pos;
    [branch] if (p1.x > 0. && p1.y > 0.) {
        d_pos = pow(pow(p1.x, exponent) + pow(p1.y, exponent), 1. / exponent);
    } else {
        d_pos = p1.x + p1.y;
    }

    float d_neg = min(max(p0.x, p0.y), 0.);
    float d = d_pos + d_neg - r1;
    return scale * (erf7(s_inv * (min_edge + d)) - erf7(s_inv * d));
}

ShadowFragmentInput shadow_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    uint shadow_id = batch_start_index + instance_id;
    Shadow shadow = shadows[shadow_id];

    ClippedVertex vertex = clip_to_mask(unit_vertex, shadow.bounds, shadow.content_mask);
    float4 device_position = to_device_position_impl(vertex.position);
    float4 color = hsla_to_rgba(shadow.color);

    ShadowFragmentInput output;
    output.position = device_position;
    output.color = color;
    output.shadow_id = shadow_id;
    output.blur = prepare_blurred_rounded_rect(shadow.shape_bounds.size, shadow.shape_corner_radii, shadow.blur_radius);

    return output;
}

float4 shadow_fragment(ShadowFragmentInput input): SV_TARGET {
    Shadow shadow = shadows[input.shadow_id];

    float alpha;
    if (shadow.blur_radius == 0.) {
        float distance = quad_sdf(scene_position(input.position), shadow.shape_bounds, shadow.shape_corner_radii);
        alpha = saturate(0.5 - distance);
    } else {
        float2 center = shadow.shape_bounds.origin + shadow.shape_bounds.size / 2.;
        alpha = blurred_rounded_rect(scene_position(input.position) - center, input.blur);
    }

    if (shadow.inset != 0u) {
        // The inset shadow is the complement of the (blurred) hole rect, clipped to the element.
        // `saturate(0.5 - d)` gives a 1-pixel antialiased edge: d <= -0.5 -> 1, d >= 0.5 -> 0.
        alpha = 1.0 - alpha;
        float element_distance = quad_sdf(scene_position(input.position), shadow.bounds, shadow.corner_radii);
        alpha *= saturate(0.5 - element_distance);
    }

    return input.color * float4(1., 1., 1., alpha);
}

/*
**
**              Path Tiles
**
*/

struct PathCurve {
    float2 p0;
    float2 p1;
    float2 a;
    float2 b;
    float sign;
    uint pad;
};

struct PathTile {
    uint paint;
    uint curve_start;
    uint curve_count;
    int backdrop;
    float2 top_left;
    float2 bottom_right;
    float2 reference;
    float2 curves_top_left;
    float2 curves_bottom_right;
};

struct PathPaint {
    Bounds bounds;
    Bounds content_mask;
    Background color;
    uint even_odd;
    uint pad;
};

StructuredBuffer<PathTile> path_tiles: register(t1);
StructuredBuffer<PathCurve> path_curves: register(t2);
StructuredBuffer<PathPaint> path_paints: register(t3);

struct PathTileFragmentInput {
    float4 position: SV_Position;
    nointerpolation uint tile_id: TEXCOORD0;
    nointerpolation float4 curve_box: TEXCOORD1;
    PreparedBackground background;
};

PathTileFragmentInput path_tile_vertex(uint vertex_id: SV_VertexID, uint tile_id: SV_InstanceID) {
    uint tile_index = batch_start_index + tile_id;
    PathTile tile = path_tiles[tile_index];
    PathPaint paint = path_paints[tile.paint];

    // Neighboring tiles store their shared edge as the same number, so clipping each corner on its
    // own gives them bit-identical edges, which the rasterizer neither overlaps nor leaves gaps
    // between. Interpolating from an origin and a size would not.
    float2 mask_top_left = paint.content_mask.origin;
    float2 mask_bottom_right = paint.content_mask.origin + paint.content_mask.size;
    float2 top_left = clamp(tile.top_left, mask_top_left, mask_bottom_right);
    float2 bottom_right = clamp(tile.bottom_right, top_left, mask_bottom_right);
    float2 position = float2(
        (vertex_id & 1u) != 0u ? bottom_right.x : top_left.x,
        (vertex_id & 2u) != 0u ? bottom_right.y : top_left.y);

    PathTileFragmentInput output;
    output.position = to_device_position_impl(position);
    output.tile_id = tile_index;
    output.curve_box = float4(tile.curves_top_left, tile.curves_bottom_right);
    output.background = prepare_background(paint.color);
    return output;
}

// Solves a*t^2 + b*t + c = 0 for the root in [0, 1] on a monotone piece.
float monotone_quadratic_root(float a, float b, float c, float direction) {
    float discriminant = max(b * b - 4.0 * a * c, 0.0);
    float denominator = b + direction * sqrt(discriminant);
    if (denominator == 0.0) {
        return 0.0;
    }
    return saturate(-2.0 * c / denominator);
}

// Coverage estimate adapted from https://github.com/EricLengyel/Slug/blob/be3c13eb7d63f9e8aa5c583e42d92c374cb91d98/SlugPixelShader.hlsl
// Copyright (c) 2017 Eric Lengyel.
// Licensed under the MIT license.

// Accumulates the curve's winding along the pixel's leftward and upward rays. Like Slug, a crossing
// within half a pixel of the center counts fractionally.
void add_curve_winding(PathCurve curve, float2 center, inout float2 winding, inout float2 weight) {
    float min_x = min(curve.p0.x, curve.p1.x);
    float max_x = max(curve.p0.x, curve.p1.x);

    [branch]
    if (curve.p0.y <= center.y && center.y < curve.p1.y) {
        [branch]
        if (max_x <= center.x - 0.5) {
            winding.x += curve.sign;
        } else {
            float t = monotone_quadratic_root(curve.a.y, curve.b.y, curve.p0.y - center.y, 1.0);
            float x = (curve.a.x * t + curve.b.x) * t + curve.p0.x;
            float distance = center.x - x;
            winding.x += curve.sign * saturate(distance + 0.5);
            weight.x = max(weight.x, saturate(1.0 - 2.0 * abs(distance)));
        }
    }

    [branch]
    if (min_x <= center.x && center.x < max_x) {
        float direction = curve.p1.x > curve.p0.x ? 1.0 : -1.0;
        [branch]
        if (curve.p1.y <= center.y - 0.5) {
            winding.y -= curve.sign * direction;
        } else if (curve.p0.y < center.y + 0.5) {
            float t = monotone_quadratic_root(curve.a.x, curve.b.x, curve.p0.x - center.x, direction);
            float y = (curve.a.y * t + curve.b.y) * t + curve.p0.y;
            float distance = center.y - y;
            winding.y -= curve.sign * direction * saturate(distance + 0.5);
            weight.y = max(weight.y, saturate(1.0 - 2.0 * abs(distance)));
        }
    }
}

// The backdrop gives the unlisted curves' winding along a leftward ray from the tile's reference
// corner. We need it at the current pixel, along both leftward and upward rays. Because paths are
// closed, chains of unlisted curves can only begin or end where a listed curve does. So, we can
// compute the winding at the current pixel by correcting the backdrop for each listed endpoint
// between its ray and the pixel.
void correct_for_endpoint(float2 endpoint, float step, float2 reference, float2 center,
                          inout float2 winding) {
    if (endpoint.x <= reference.x) {
        winding.x -= step * (float(endpoint.y <= center.y) - float(endpoint.y <= reference.y));
    }
    if (endpoint.y <= reference.y && endpoint.x <= center.x) {
        winding.y += step;
    }
}

float4 path_tile_fragment(PathTileFragmentInput input): SV_Target {
    float2 center = floor(scene_position(input.position)) + 0.5;
    if (input.background.tag == 0u
        && (any(center < input.curve_box.xy) || any(center > input.curve_box.zw))) {
        return input.background.color0;
    }
    PathTile tile = path_tiles[input.tile_id];
    PathPaint paint = path_paints[tile.paint];

    float2 winding = float(tile.backdrop);
    float2 weight = float2(0.0, 0.0);
    [loop]
    for (uint i = 0u; i < tile.curve_count; i++) {
        PathCurve curve = path_curves[tile.curve_start + i];
        if (min(curve.p0.x, curve.p1.x) >= center.x + 0.5) {
            break;
        }
        if (curve.p0.y < center.y + 0.5) {
            add_curve_winding(curve, center, winding, weight);
            correct_for_endpoint(curve.p0, curve.sign, tile.reference, center, winding);
            correct_for_endpoint(curve.p1, -curve.sign, tile.reference, center, winding);
        }
    }

    // Weight the winding computed by each ray by its nearest crossing's distance from the pixel center,
    // using Slug's technique.
    float coverage = max(
        abs(dot(winding, weight)) / max(weight.x + weight.y, 1.0 / 65536.0),
        min(abs(winding.x), abs(winding.y)));
    coverage = paint.even_odd != 0u
        ? 1.0 - abs(1.0 - frac(coverage * 0.5) * 2.0)
        : saturate(coverage);

    if (coverage == 0.0) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }

    float4 color =
        background_color(input.background, paint.color, paint.bounds, scene_position(input.position));
    return float4(color.rgb, color.a * coverage);
}

/*
**
**              Underlines
**
*/

struct Underline {
    uint order;
    float wave_thickness;
    Bounds bounds;
    Bounds content_mask;
    Hsla color;
    float thickness;
    uint wavy;
};

struct UnderlineFragmentInput {
  nointerpolation uint underline_id: TEXCOORD0;
  float4 position: SV_Position;
  nointerpolation float4 color: COLOR;
};

StructuredBuffer<Underline> underlines: register(t1);

UnderlineFragmentInput underline_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    uint underline_id = batch_start_index + instance_id;
    Underline underline = underlines[underline_id];
    ClippedVertex vertex = clip_to_mask(unit_vertex, underline.bounds, underline.content_mask);
    float4 device_position = to_device_position_impl(vertex.position);
    float4 color = hsla_to_rgba(underline.color);

    UnderlineFragmentInput output;
    output.position = device_position;
    output.color = color;
    output.underline_id = underline_id | (underline.wavy == 0u ? SIMPLE_PRIMITIVE_FLAG : 0u);
    return output;
}

float4 underline_fragment(UnderlineFragmentInput input): SV_Target {
    const float WAVE_FREQUENCY = 2.0;
    const float WAVE_HEIGHT_RATIO = 0.8;

    if ((input.underline_id & SIMPLE_PRIMITIVE_FLAG) != 0u) {
        return input.color;
    }

    Underline underline = underlines[input.underline_id];
    float half_thickness = underline.thickness * 0.5;
    float2 origin = underline.bounds.origin;

    float2 st = ((scene_position(input.position) - origin) / underline.bounds.size.y) - float2(0., 0.5);
    float frequency = (M_PI_F * WAVE_FREQUENCY * underline.wave_thickness) / underline.bounds.size.y;
    float amplitude = (underline.wave_thickness * WAVE_HEIGHT_RATIO) / underline.bounds.size.y;

    float sine = sin(st.x * frequency) * amplitude;
    float dSine = cos(st.x * frequency) * amplitude * frequency;
    float distance = (st.y - sine) / sqrt(1. + dSine * dSine);
    float distance_in_pixels = distance * underline.bounds.size.y;
    float distance_from_top_border = distance_in_pixels - half_thickness;
    float distance_from_bottom_border = distance_in_pixels + half_thickness;
    float alpha = saturate(
        0.5 - max(-distance_from_bottom_border, distance_from_top_border));
    return input.color * float4(1., 1., 1., alpha);
}

/*
**
**              Monochrome sprites
**
*/

struct MonochromeSprite {
    uint order;
    uint pad;
    AtlasTile tile;
    Bounds bounds;
    Bounds content_mask;
    Hsla color;
    TransformationMatrix transformation;
};

struct MonochromeSpriteFragmentInput {
    float4 position: SV_Position;
    float2 tile_position: POSITION;
    nointerpolation float4 color: COLOR;
    float4 clip_distance: SV_ClipDistance;
    nointerpolation float4 tile_texel_centers: TEXCOORD2;
};

StructuredBuffer<MonochromeSprite> mono_sprites: register(t1);

// The texture coordinates of the centers of a tile's first and last texels. Sampling between
// them never reaches past the tile, so filtering doesn't blend in what's next to it in the atlas.
float4 tile_texel_centers(AtlasTile tile) {
    float2 atlas_size;
    t_sprite.GetDimensions(atlas_size.x, atlas_size.y);
    float2 first = float2(tile.bounds.origin) + 0.5;
    float2 last = float2(tile.bounds.origin) + float2(tile.bounds.size) - 0.5;
    return float4(first, last) / atlas_size.xyxy;
}

MonochromeSpriteFragmentInput monochrome_sprite_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    uint sprite_id = batch_start_index + instance_id;
    MonochromeSprite sprite = mono_sprites[sprite_id];
    float4 device_position =
        to_device_position_transformed(unit_vertex, sprite.bounds, sprite.transformation);
    float4 clip_distance = distance_from_clip_rect_transformed(unit_vertex, sprite.bounds, sprite.content_mask, sprite.transformation);
    float2 tile_position = to_tile_position(unit_vertex, sprite.tile);
    float4 color = hsla_to_rgba(sprite.color);

    MonochromeSpriteFragmentInput output;
    output.position = device_position;
    output.tile_position = tile_position;
    output.color = color;
    output.clip_distance = clip_distance;
    output.tile_texel_centers = tile_texel_centers(sprite.tile);
    return output;
}

// Adapted from https://github.com/microsoft/terminal/blob/1283c0f5b99a2961673249fa77c6b986efb5086c/src/renderer/atlas/dwrite.hlsl
// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

float color_brightness(float3 color) {
    // REC. 601 luminance coefficients for perceived brightness
    return dot(color, float3(0.30f, 0.59f, 0.11f));
}

float light_on_dark_contrast(float enhancedContrast, float3 color) {
    float brightness = color_brightness(color);
    float multiplier = saturate(4.0f * (0.75f - brightness));
    return enhancedContrast * multiplier;
}

float enhance_contrast(float alpha, float k) {
    return alpha * (k + 1.0f) / (alpha * k + 1.0f);
}

float3 enhance_contrast3(float3 alpha, float k) {
    return alpha * (k + 1.0f) / (alpha * k + 1.0f);
}

float apply_alpha_correction(float a, float b, float4 g) {
    float brightness_adjustment = g.x * b + g.y;
    float correction = brightness_adjustment * a + (g.z * b + g.w);
    return a + a * (1.0f - a) * correction;
}

float3 apply_alpha_correction3(float3 a, float3 b, float4 g) {
    float3 brightness_adjustment = g.x * b + g.y;
    float3 correction = brightness_adjustment * a + (g.z * b + g.w);
    return a + a * (1.0f - a) * correction;
}

float apply_contrast_and_gamma_correction(float sample, float3 color, float enhanced_contrast_factor, float4 gamma_ratios) {
    float enhanced_contrast = light_on_dark_contrast(enhanced_contrast_factor, color);
    float brightness = color_brightness(color);

    float contrasted = enhance_contrast(sample, enhanced_contrast);
    return apply_alpha_correction(contrasted, brightness, gamma_ratios);
}

float3 apply_contrast_and_gamma_correction3(float3 sample, float3 color, float enhanced_contrast_factor, float4 gamma_ratios) {
    float enhanced_contrast = light_on_dark_contrast(enhanced_contrast_factor, color);

    float3 contrasted = enhance_contrast3(sample, enhanced_contrast);
    return apply_alpha_correction3(contrasted, color, gamma_ratios);
}

float4 monochrome_sprite_fragment(MonochromeSpriteFragmentInput input): SV_Target {
    // A sprite drawn bigger than its tile, or rotated, samples past its outermost texel centers.
    float2 tile_position = clamp(
        input.tile_position, input.tile_texel_centers.xy, input.tile_texel_centers.zw);
    float sample = t_sprite.Sample(s_sprite, tile_position).r;
    float alpha_corrected = apply_contrast_and_gamma_correction(sample, input.color.rgb, grayscale_enhanced_contrast, gamma_ratios);
    return float4(input.color.rgb, input.color.a * alpha_corrected);
}

MonochromeSpriteFragmentInput subpixel_sprite_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    return monochrome_sprite_vertex(vertex_id, instance_id);
}

SubpixelSpriteFragmentOutput subpixel_sprite_fragment(MonochromeSpriteFragmentInput input) {
    // A sprite drawn bigger than its tile, or rotated, samples past its outermost texel centers.
    float2 tile_position = clamp(
        input.tile_position, input.tile_texel_centers.xy, input.tile_texel_centers.zw);
    float3 sample = t_sprite.Sample(s_sprite, tile_position).rgb;
    if (is_bgr) {
        sample = sample.bgr;
    }
    float3 alpha_corrected = apply_contrast_and_gamma_correction3(sample, input.color.rgb, subpixel_enhanced_contrast, gamma_ratios);

    SubpixelSpriteFragmentOutput output;
    output.foreground = float4(input.color.rgb, 1.0f);
    output.alpha = float4(input.color.a * alpha_corrected, 1.0f);
    return output;
}

/*
**
**              Polychrome sprites
**
*/

struct PolychromeSprite {
    uint order;
    uint pad;
    AtlasTile tile;
    uint grayscale;
    float opacity;
    Bounds bounds;
    Bounds content_mask;
    Corners corner_radii;
};

struct PolychromeSpriteFragmentInput {
    nointerpolation uint sprite_id: TEXCOORD0;
    float4 position: SV_Position;
    float2 tile_position: POSITION;
    nointerpolation float opacity: TEXCOORD1;
    nointerpolation float4 tile_texel_centers: TEXCOORD2;
};

StructuredBuffer<PolychromeSprite> poly_sprites: register(t1);

PolychromeSpriteFragmentInput polychrome_sprite_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    uint sprite_id = batch_start_index + instance_id;
    PolychromeSprite sprite = poly_sprites[sprite_id];
    ClippedVertex vertex = clip_to_mask(unit_vertex, sprite.bounds, sprite.content_mask);
    float4 device_position = to_device_position_impl(vertex.position);
    float2 tile_position = to_tile_position(vertex.unit_vertex, sprite.tile);

    PolychromeSpriteFragmentInput output;
    output.position = device_position;
    output.tile_position = tile_position;
    bool simple = !has_rounded_corners(sprite.corner_radii) && sprite.grayscale == 0u;
    output.sprite_id = sprite_id | (simple ? SIMPLE_PRIMITIVE_FLAG : 0u);
    output.opacity = sprite.opacity;
    output.tile_texel_centers = tile_texel_centers(sprite.tile);
    return output;
}

float4 polychrome_sprite_fragment(PolychromeSpriteFragmentInput input): SV_Target {
    // An image drawn bigger than it is samples past its outermost texel centers.
    float2 tile_position = clamp(
        input.tile_position, input.tile_texel_centers.xy, input.tile_texel_centers.zw);
    float4 color = t_sprite.Sample(s_sprite, tile_position);
    if ((input.sprite_id & SIMPLE_PRIMITIVE_FLAG) != 0u) {
        return float4(color.rgb, color.a * input.opacity);
    }

    PolychromeSprite sprite = poly_sprites[input.sprite_id];
    if (sprite.grayscale != 0u) {
        color.rgb = dot(color.rgb, GRAYSCALE_FACTORS);
    }
    float distance = quad_sdf(scene_position(input.position), sprite.bounds, sprite.corner_radii);
    color.a *= input.opacity * saturate(0.5 - distance);
    return color;
}

/*
**
**              Effect layers
**
*/

// Layer textures hold premultiplied colors: drawing over a transparent target
// leaves them so.
Texture2D<float4> t_layer: register(t4);
Texture2D<float4> t_layer_blurred: register(t5);
Texture2D<float4> t_layer_glow: register(t6);
// What is behind, with ever more blurred copies as its mip levels.
Texture2D<float4> t_backdrop: register(t7);

static const uint COMPOSITE_OVER = 0u;
static const uint COMPOSITE_BACKDROP = 1u;
static const uint COMPOSITE_BLEND = 2u;

// Bits of `composite_smooth`.
static const uint SMOOTH_LAYER = 1u;
static const uint SMOOTH_GLOW = 2u;

static const uint MAX_GLASS_SHAPES = 8u;

cbuffer CompositeParams: register(b2) {
    // The quad to draw, in the layer's coordinates.
    float4 composite_rect;
    // From the layer's coordinates to the window's: rows of a 2x2 matrix, then
    // a translation.
    float4 composite_matrix;
    float2 composite_translation;
    float composite_opacity;
    uint composite_mode;
    float4 composite_content_mask;
    // Where the layer's textures start, in the layer's coordinates, and the
    // texture coordinates per layer pixel of the sharp texture.
    float2 composite_texture_origin;
    float2 composite_sharp_scale;
    // Texture coordinates per layer pixel of the blurred (xy) and glow (zw) textures.
    float4 composite_blur_scale;
    float4 composite_glow_color;
    float2 composite_glow_offset;
    uint composite_has_blur;
    uint composite_has_glow;
    float4 composite_clip_bounds;
    float4 composite_clip_radii;
    uint composite_has_clip;
    uint composite_mask_stop_count;
    uint composite_blend_mode;
    // Which textures were blurred at a lower resolution: see SMOOTH_*.
    uint composite_smooth;
    float4 composite_mask_line;
    float4 composite_mask_offsets;
    float4 composite_mask_alphas;
    // The texels of the backdrop's first level that hold something: from (xy)
    // and to (zw).
    float4 composite_backdrop_texels;
    // Where those texels start in window coordinates, and the reciprocal of the
    // texture's size.
    float2 composite_backdrop_origin;
    float2 composite_backdrop_scale;
    // The glass's color: rows of a 3x4 matrix for what is behind.
    float4 composite_face[3];
    float composite_compression;
    // The standard deviations of the blur in the middle, at the edge and of
    // the surroundings, in window pixels.
    float composite_blur;
    float composite_edge_blur;
    float composite_surroundings_blur;
    float composite_darken;
    float composite_lighten;
    float composite_lens_depth;
    float composite_lens_distance;
    // The strip along the edge with a mirror image: its width, and the lens
    // that makes it.
    float composite_mirror_width;
    float composite_mirror_depth;
    float composite_mirror_distance;
    float composite_mirror_pad;
    // Unit vectors towards the key and the fill light.
    float2 composite_key_direction;
    float2 composite_fill_direction;
    float composite_key_strength;
    float composite_fill_strength;
    float composite_rim_width;
    float composite_rim_spread;
    // How the light changes what it falls on: saturation, gain and lift.
    float3 composite_light;
    float composite_light_response;
    float composite_glow_strength;
    float composite_glow_width;
    float composite_outline_width;
    float composite_outline_opacity;
    float composite_outline_lit_opacity;
    float composite_noise;
    float composite_bleed_distance;
    float composite_bleed_width;
    float composite_bleed_strength;
    float composite_bleed_blur;
    float2 composite_shadow_offset;
    float composite_shadow_blur;
    float composite_shadow_opacity;
    float2 composite_touch_position;
    float composite_touch_radius;
    float composite_touch_strength;
    uint composite_shape_count;
    float composite_shape_smoothness;
    // The size of a window pixel in the layer's coordinates.
    float composite_pixel;
    // The backdrop's last level.
    float composite_last_level;
    float2 composite_pad;
    // The line of light along the upper edge: its color and opacity, its color
    // at the head, and that of the rest of the way.
    float4 composite_trail_color;
    float4 composite_trail_tip;
    float4 composite_trail_groove;
    // How far the light has got, how long the whole way is, how far inside the
    // edge it runs, and half its width.
    float composite_trail_along;
    float composite_trail_length;
    float composite_trail_inset;
    float composite_trail_half_width;
    // Where the head is, and how far its glow reaches into the glass.
    float2 composite_trail_head;
    float2 composite_trail_reach;
    float composite_trail_head_radius;
    float composite_trail_fade;
    float composite_trail_halo;
    float composite_trail_halo_opacity;
    float composite_trail_glow;
    float composite_trail_lift;
    float composite_trail_shade;
    // A point on the way that is marked.
    float composite_trail_mark;
    // The glow does not lift anything above this.
    float composite_trail_ceiling;
    float3 composite_trail_pad;
    // Each piece's origin and size, in the layer's coordinates.
    float4 composite_shapes[MAX_GLASS_SHAPES];
    float4 composite_shape_radii[MAX_GLASS_SHAPES / 4u];
};

struct CompositeFragmentInput {
    float4 position: SV_Position;
    float2 local: TEXCOORD0;
    float4 clip_distance: SV_ClipDistance;
};

CompositeFragmentInput effect_composite_vertex(uint vertex_id: SV_VertexID) {
    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    float2 local = composite_rect.xy + unit_vertex * composite_rect.zw;
    float2 window = float2(dot(composite_matrix.xy, local), dot(composite_matrix.zw, local))
        + composite_translation;
    Bounds mask;
    mask.origin = composite_content_mask.xy;
    mask.size = composite_content_mask.zw;

    CompositeFragmentInput output;
    output.position = to_device_position_impl(window);
    output.local = local;
    output.clip_distance = distance_from_clip_rect_impl(window, mask);
    return output;
}

float composite_clip_distance(float2 local) {
    Bounds bounds;
    bounds.origin = composite_clip_bounds.xy;
    bounds.size = composite_clip_bounds.zw;
    Corners radii;
    radii.top_left = composite_clip_radii.x;
    radii.top_right = composite_clip_radii.y;
    radii.bottom_right = composite_clip_radii.z;
    radii.bottom_left = composite_clip_radii.w;
    return quad_sdf(local, bounds, radii);
}

float composite_coverage(float2 local) {
    if (composite_has_clip == 0u) {
        return 1.0;
    }
    return saturate(0.5 - composite_clip_distance(local));
}

// How far a continuous corner reaches along each side, in corner radii.
static const float CORNER_REACH = 1.52866495;

// A distance to the glass's edge, negative inside, and its gradient. The
// gradient is shorter than 1 where pieces join.
struct Edge {
    float distance;
    float2 normal;
};

// The edge of a rectangle with continuous corners: their curvature sets in
// gradually, up to CORNER_REACH radii from the corner. Where a side is too short
// for that they turn into circular arcs, so that a radius of half the side
// makes a capsule. `p` is relative to the center.
Edge continuous_corner_edge(float2 p, float2 half_size, float radius) {
    float2 side = float2(p.x < 0.0 ? -1.0 : 1.0, p.y < 0.0 ? -1.0 : 1.0);
    radius = max(radius, 1e-2);
    float reach = radius * CORNER_REACH;
    float2 circular = saturate((reach - half_size) / (reach - radius));
    float2 from_corner = abs(p) - half_size;

    float2 t = max((from_corner + reach) / reach, 0.0);
    float t_length = length(t);
    float longer = max(t.x, t.y);
    float ratio = longer > 0.0 ? min(t.x, t.y) / longer : 0.0;
    float bulge = (((3.15600991 - ratio * 0.926054001) * ratio - 3.64122009) * ratio
        + 1.26803005) * ratio + 0.268530995;
    float smooth_corner = t_length + 1.0 - 1.0 / (1.0 - ratio * ratio * saturate(t_length) * bulge);
    float2 arc = max(t * CORNER_REACH - (CORNER_REACH - 1.0), 0.0);
    float circular_corner = (length(arc) - 1.0) / CORNER_REACH + 1.0;
    float2 corner = lerp(smooth_corner, circular_corner, circular);
    // The curve starts along the side whose axis is `circular`'s.
    float across = saturate(t.y > t.x ? ratio - 0.5 : 1.5 - ratio);
    float corner_distance = lerp(corner.x, corner.y, across) - 1.0;

    float2 q = from_corner + lerp(reach, radius, max(circular.x, circular.y));
    float2 outward = max(q, 0.0);
    float outward_length = length(outward);

    Edge edge;
    edge.distance = min(max(q.x, q.y), 0.0) + reach * corner_distance;
    edge.normal = side * (outward_length > 0.0
        ? outward / outward_length
        : (q.x > q.y ? float2(1.0, 0.0) : float2(0.0, 1.0)));
    return edge;
}

// Joins two edges with a fillet where both are within `reach`.
Edge join_edges(Edge a, Edge b, float reach) {
    float overlap = saturate((reach - abs(a.distance - b.distance)) / max(reach, 1e-3));
    float share = 0.5 * overlap;
    Edge near = b;
    Edge far = a;
    if (a.distance < b.distance) {
        near = a;
        far = b;
    }
    Edge edge;
    edge.distance = near.distance - 0.25 * reach * overlap * overlap;
    edge.normal = lerp(near.normal, far.normal, share);
    return edge;
}

// The glass's edge: that of the bounds, or of the pieces joined.
Edge glass_edge(float2 local) {
    if (composite_shape_count == 0u) {
        float2 half_size = 0.5 * composite_clip_bounds.zw;
        float2 p = local - composite_clip_bounds.xy - half_size;
        float2 radii = p.x < 0.0 ? composite_clip_radii.xw : composite_clip_radii.yz;
        return continuous_corner_edge(p, half_size, p.y < 0.0 ? radii.x : radii.y);
    }
    Edge edge;
    edge.distance = 1e9;
    edge.normal = 0.0;
    for (uint i = 0u; i < composite_shape_count; i++) {
        float4 shape = composite_shapes[i];
        float2 half_size = 0.5 * shape.zw;
        Edge piece = continuous_corner_edge(
            local - shape.xy - half_size, half_size, composite_shape_radii[i >> 2u][i & 3u]);
        edge = join_edges(edge, piece, composite_shape_smoothness);
    }
    return edge;
}

float composite_mask(float2 local) {
    if (composite_mask_stop_count == 0u) {
        return 1.0;
    }
    float2 axis = composite_mask_line.zw - composite_mask_line.xy;
    float t = dot(local - composite_mask_line.xy, axis) / max(dot(axis, axis), 1e-6);
    float alpha = composite_mask_alphas.x;
    [unroll] for (uint i = 1u; i < 4u; i++) {
        if (i < composite_mask_stop_count && t > composite_mask_offsets[i - 1u]) {
            float span = max(composite_mask_offsets[i] - composite_mask_offsets[i - 1u], 1e-6);
            float progress = saturate((t - composite_mask_offsets[i - 1u]) / span);
            alpha = lerp(composite_mask_alphas[i - 1u], composite_mask_alphas[i], progress);
        }
    }
    return alpha;
}

// A cubic B-spline of a mip level read in four bilinear samples, at `position`
// in its texels and only from those between `first` and `last`. Images
// blurred at a lower resolution are magnified with it: bilinear magnification
// leaves creases at the texel boundaries that read as blocks.
float4 sample_smooth(
    Texture2D<float4> source, float2 position, float2 first, float2 last, float2 texel, float level) {
    float2 coordinate = clamp(position, first, last) - 0.5;
    float2 index = floor(coordinate);
    float2 f = coordinate - index;
    float2 f2 = f * f;
    float2 f3 = f2 * f;
    float2 w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    float2 w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    float2 w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    float2 w3 = f3 / 6.0;
    float2 g0 = w0 + w1;
    float2 g1 = w2 + w3;
    float2 p0 = clamp(index - 0.5 + w1 / g0, first, last) * texel;
    float2 p1 = clamp(index + 1.5 + w3 / g1, first, last) * texel;
    return g0.y * (g0.x * source.SampleLevel(s_sprite, p0, level)
            + g1.x * source.SampleLevel(s_sprite, float2(p1.x, p0.y), level))
        + g1.y * (g0.x * source.SampleLevel(s_sprite, float2(p0.x, p1.y), level)
            + g1.x * source.SampleLevel(s_sprite, p1, level));
}

float4 layer_smooth(Texture2D<float4> source, float2 uv) {
    float2 size;
    source.GetDimensions(size.x, size.y);
    return sample_smooth(source, uv * size, 0.0, size, 1.0 / size, 0.0);
}

// The variance of the widest blur read from the first level alone.
static const float FIRST_LEVEL_VARIANCE = 2.0;

float4 backdrop_texel(float2 position) {
    float2 first = composite_backdrop_texels.xy + 0.5;
    float2 last = composite_backdrop_texels.zw - 0.5;
    return t_backdrop.SampleLevel(
        s_sprite, clamp(position, first, last) * composite_backdrop_scale, 0.0);
}

// The backdrop's first level at `window`, blurred with `variance`.
float4 backdrop_first_level(float2 window, float variance) {
    float2 position = window - composite_backdrop_origin;
    if (variance < 0.04) {
        return backdrop_texel(position);
    }
    // A Gaussian two texels wide to each side, whose outer pairs are read in
    // one sample each.
    float2 weights = exp(float2(-0.5, -2.0) / variance);
    float pair = weights.x + weights.y;
    float offset = (weights.x + 2.0 * weights.y) / pair;
    float side = pair / (1.0 + 2.0 * pair);
    float center = 1.0 - 2.0 * side;
    float2 x = float2(offset, 0.0);
    float2 y = float2(0.0, offset);
    return center * center * backdrop_texel(position)
        + center * side * (backdrop_texel(position - x) + backdrop_texel(position + x)
            + backdrop_texel(position - y) + backdrop_texel(position + y))
        + side * side * (backdrop_texel(position - x - y) + backdrop_texel(position + x - y)
            + backdrop_texel(position - x + y) + backdrop_texel(position + x + y));
}

// One of the backdrop's halved levels at `window`.
float4 backdrop_level(float2 window, float level) {
    float size = exp2(level);
    float2 first = floor(composite_backdrop_texels.xy / size) + 0.5;
    float2 last = ceil(composite_backdrop_texels.zw / size) - 0.5;
    float2 position = (window - composite_backdrop_origin) / size;
    return sample_smooth(t_backdrop, position, first, last, composite_backdrop_scale * size, level);
}

// The variance of a halved level with its magnification.
float level_variance(float level) {
    return (5.0 * exp2(2.0 * level) - 4.0) / 3.0;
}

// The backdrop at `window`, blurred with standard deviation `sigma`. The two
// levels around it are mixed to its variance, so that it can change smoothly.
float4 backdrop_sample(float2 window, float sigma) {
    float variance = sigma * sigma;
    if (variance <= FIRST_LEVEL_VARIANCE || composite_last_level < 1.0) {
        return backdrop_first_level(window, min(variance, FIRST_LEVEL_VARIANCE));
    }
    if (variance >= level_variance(composite_last_level)) {
        return backdrop_level(window, composite_last_level);
    }
    float level = floor(0.5 * log2((3.0 * variance + 4.0) / 5.0) + 1e-4);
    float from = level < 1.0 ? FIRST_LEVEL_VARIANCE : level_variance(level);
    float4 color = level < 1.0
        ? backdrop_first_level(window, FIRST_LEVEL_VARIANCE)
        : backdrop_level(window, level);
    float mixed = saturate((variance - from) / (level_variance(level + 1.0) - from));
    return mixed < 0.004 ? color : lerp(color, backdrop_level(window, level + 1.0), mixed);
}

float3 unpremultiply(float4 color) {
    return color.rgb / max(color.a, 1e-5);
}

// The integral of a Gaussian of deviation sqrt(0.5) from `t` on.
float gaussian_tail(float t) {
    t = clamp(t, -2.0, 2.0);
    float t2 = t * t;
    return (((0.00295448303 * t2 - 0.0344543457) * t2 + 0.168212891) * t2 - 0.560546875) * t + 0.5;
}

// The color of the glass over `behind`. `surroundings` is the luminance of a
// wide area around it: glass turns darker over a light one and lighter over a
// dark one, as far as it is told to.
float3 glass_face(float3 behind, float surroundings) {
    float luminance = dot(behind, GRAYSCALE_FACTORS);
    // Takes more from light colors, and gives back some of the saturation that
    // costs them.
    float kept = saturate(1.0 - luminance * composite_compression);
    float3 color = kept * lerp(luminance.xxx, behind, 1.3 - 0.3 * kept);
    float4 source = float4(color, 1.0);
    color = float3(
        dot(composite_face[0], source), dot(composite_face[1], source), dot(composite_face[2], source));
    color *= 1.0 - composite_darken * surroundings;
    return 1.0 - (1.0 - color) * (1.0 - composite_lighten * (1.0 - surroundings));
}

// The height of a bevel shaped like a quarter circle at `x` of its depth.
float bevel_height(float x) {
    return sqrt((2.0 - x) * x);
}

// How much of a light the edge catches that faces it by `facing`, a cosine.
float light_facing(float facing) {
    return saturate((facing - composite_rim_spread) / max(1.0 - composite_rim_spread, 1e-3));
}

// Where a point is in relation to the line of light along the upper edge.
struct TrailPlace {
    // How far along the line the nearest point of it is; beyond the ends it
    // goes on straight.
    float along;
    // How far the point is from the line.
    float across;
};

// The line begins at the lower end of the upper left corner and ends at that
// of the right one, with corners as arcs for the length.
TrailPlace trail_place(float2 local, Edge edge) {
    float2 size = composite_clip_bounds.zw;
    float2 p = local - composite_clip_bounds.xy;
    bool is_left = p.x < 0.5 * size.x;
    float radius = is_left ? composite_clip_radii.x : composite_clip_radii.y;
    float arc = max(radius - composite_trail_inset, 1e-2);
    // From the center of the nearer corner, with x growing inwards.
    float2 v = float2((is_left ? p.x : size.x - p.x) - radius, p.y - radius);
    float on_edge = abs(edge.distance + composite_trail_inset);
    bool faces_up = edge.normal.y < -1e-3;

    TrailPlace place;
    float from_end;
    if (v.x >= 0.0) {
        from_end = 0.5 * M_PI_F * arc + v.x;
        place.across = faces_up ? on_edge : abs(p.y - composite_trail_inset);
    } else if (v.y >= 0.0) {
        from_end = -v.y;
        place.across = abs(v.x + arc);
    } else {
        from_end = arc * atan2(-v.y, -v.x);
        place.across = faces_up ? on_edge : abs(length(v) - arc);
    }
    place.along = is_left ? from_end : composite_trail_length - from_end;
    return place;
}

float gaussian(float distance, float deviation) {
    float t = distance / max(deviation, 1e-3);
    return exp(-0.5 * t * t);
}

// How close to the head a point of the line is: 0 where it has its own color,
// 1 at the head.
float trail_late(TrailPlace place) {
    return smoothstep(0.0, 1.0,
        1.0 - (composite_trail_along - place.along) / max(composite_trail_fade, 1e-3));
}

// The light that the line throws into the glass: along what is lit, and wide
// around the head. It adds to what is dark and colors what is light, so that
// what shows through the glass stays in it.
float3 trail_glow(float3 color, float2 local, TrailPlace place) {
    float beyond = max(max(place.along - composite_trail_along, -place.along), 0.0);
    float along = 0.22 * exp(-length(float2(beyond, place.across)) / (0.25 * composite_trail_reach.y));
    float reach = saturate(1.0 - length((local - composite_trail_head) / composite_trail_reach));
    float wide = reach * reach;
    float amount = composite_trail_glow * composite_trail_color.a * (along + wide - along * wide);
    float3 light = composite_trail_color.rgb;
    return color + amount * (composite_trail_lift * light * saturate(1.0 - color / composite_trail_ceiling)
        - composite_trail_shade * (1.0 - light) * color);
}

float4 light_over(float4 below, float3 color, float alpha) {
    return below * (1.0 - alpha) + float4(color, 1.0) * alpha;
}

// The line itself with its halo, over the glass and what is around it.
float4 trail_line(float4 below, TrailPlace place) {
    float opacity = composite_trail_color.a;
    float beyond = max(max(place.along - composite_trail_along, -place.along), 0.0);
    float played = length(float2(beyond, place.across));
    float to_head = length(float2(place.along - composite_trail_along, place.across));
    float late = trail_late(place);
    float3 color = lerp(composite_trail_color.rgb, composite_trail_tip.rgb, late);
    float halo = composite_trail_halo;
    float strength = composite_trail_halo_opacity * opacity;
    float edge = 0.5 * composite_pixel;

    float beyond_way = max(max(place.along - composite_trail_length, -place.along), 0.0);
    float way = length(float2(beyond_way, place.across));
    below = light_over(below, composite_trail_groove.rgb, composite_trail_groove.a * opacity
        * saturate((composite_trail_half_width - way + edge) / composite_pixel));

    float outside_line = max(played - composite_trail_half_width, 0.0);
    below = light_over(below, composite_trail_color.rgb, 0.4 * strength * gaussian(to_head, 3.6 * halo));
    below = light_over(below, lerp(composite_trail_color.rgb, color, 0.6),
        strength * gaussian(outside_line, halo));
    // White next to the head washes out text below it, so this does not get
    // stronger with the rest.
    float outside_head = max(to_head - composite_trail_head_radius, 0.0);
    below = light_over(below, composite_trail_tip.rgb,
        min(1.5 * strength, 0.35 * opacity) * gaussian(outside_head, 1.5 * halo));

    below = light_over(below, color,
        opacity * saturate((composite_trail_half_width - played + edge) / composite_pixel));
    if (composite_trail_mark >= 0.0) {
        float to_mark = length(float2(place.along - composite_trail_mark, place.across));
        below = light_over(below, composite_trail_tip.rgb,
            0.7 * opacity * saturate((0.75 * composite_trail_head_radius - to_mark + edge) / composite_pixel));
    }
    return light_over(below, 1.0,
        opacity * saturate((composite_trail_head_radius - to_head + edge) / composite_pixel));
}

// The glass inside its edge, its outline and shadow outside.
float4 glass_surface(float2 local, float2 window, Edge edge, TrailPlace place) {
    float steepness = min(length(edge.normal), 1.0);
    float distance = edge.distance;
    float coverage = saturate(0.5 - distance / composite_pixel);
    float2 normal = float2(
        dot(composite_matrix.xy, edge.normal), dot(composite_matrix.zw, edge.normal)) * composite_pixel;
    float key = light_facing(dot(normal, composite_key_direction));
    float fill = light_facing(dot(normal, composite_fill_direction));

    float outside = 0.0;
    if (coverage < 1.0) {
        if (composite_shadow_opacity > 0.0) {
            float shadow_distance = glass_edge(local - composite_shadow_offset).distance;
            outside = composite_shadow_opacity
                * gaussian_tail(shadow_distance / (1.41421356 * composite_shadow_blur));
        }
        if (composite_outline_width > 0.0) {
            float outline = saturate(0.5 + (composite_outline_width - distance) / composite_pixel);
            outline *= lerp(composite_outline_opacity, composite_outline_lit_opacity, max(key, fill));
            outside = 1.0 - (1.0 - outside) * (1.0 - outline);
        }
        if (coverage <= 0.0) {
            return float4(0.0, 0.0, 0.0, outside);
        }
    }

    // The bevel bends what is behind it a little. In a strip along the edge it
    // shows a mirror image of what is further inside instead. One lens for both
    // would turn round somewhere between them and draw out whatever is there.
    float depth = max(-distance, 0.0);
    float sigma = composite_blur;
    float2 inwards = -normal / composite_pixel;
    float mirrored = composite_mirror_width > 0.0
        ? 1.0 - smoothstep(0.6, 1.0, depth / composite_mirror_width) : 0.0;
    float4 behind = 0.0;
    if (mirrored < 1.0) {
        float bend = 0.0;
        if (depth < composite_lens_depth) {
            float x = depth / composite_lens_depth;
            bend = composite_lens_distance * (1.0 - bevel_height(x));
            sigma = lerp(composite_edge_blur, sigma, smoothstep(0.0, 1.0, x));
        }
        behind = backdrop_sample(window + inwards * bend, sigma);
    }
    if (mirrored > 0.0) {
        float x = saturate(depth / composite_mirror_depth);
        float height = bevel_height(x);
        // Next to the edge a pixel shows a long way of what is behind. Without
        // the blur to match, single lines of it would flash up there in passing.
        float shrinking = composite_mirror_distance * steepness * (1.0 - x)
            / (composite_mirror_depth * max(height, 0.1)) - 1.0;
        float4 image = backdrop_sample(
            window + inwards * composite_mirror_distance * (1.0 - height),
            max(composite_edge_blur, 0.25 * shrinking));
        behind = lerp(behind, image, mirrored);
    }

    float surroundings = 0.0;
    if (composite_surroundings_blur > 0.0) {
        surroundings = dot(
            unpremultiply(backdrop_sample(window, composite_surroundings_blur)), GRAYSCALE_FACTORS);
    }
    float3 color = saturate(glass_face(unpremultiply(behind), surroundings));

    if (depth < composite_bleed_width) {
        // Light colors just outside spill over the edge.
        float3 spilled = unpremultiply(backdrop_sample(
            window + normal * (composite_bleed_distance / composite_pixel), composite_bleed_blur));
        float luminance = dot(spilled, GRAYSCALE_FACTORS);
        float fade = 1.0 - depth / composite_bleed_width;
        color = lerp(color, saturate(lerp(luminance.xxx, spilled, 1.3)),
            composite_bleed_strength * luminance * fade * fade * steepness);
    }

    if (depth < max(composite_rim_width, composite_glow_width) + composite_pixel) {
        // A sharp line of light along the edge and a soft one behind it.
        float rim = saturate(0.5 + (composite_rim_width - depth) / composite_pixel);
        float glow = composite_glow_strength * saturate(1.0 - depth / max(composite_glow_width, 1e-3));
        float2 lights = float2(key, fill) * (rim + glow - rim * glow);
        lights /= composite_light_response * (1.0 - lights) + 1.0;
        float light = saturate(dot(lights, float2(composite_key_strength, composite_fill_strength)));
        float3 lit = lerp(dot(color, GRAYSCALE_FACTORS).xxx, color, composite_light.x)
            * composite_light.y + composite_light.z;
        color = lerp(color, saturate(lit), light);
    }

    if (composite_trail_color.a > 0.0) {
        color = trail_glow(color, local, place);
    }

    if (composite_touch_strength > 0.0) {
        float2 delta = (window - composite_touch_position) / max(composite_touch_radius, 1e-3);
        color = lerp(color, 1.0, composite_touch_strength * exp(-dot(delta, delta)));
    }

    float4 material = float4(color, 1.0) * behind.a;
    if (composite_noise > 0.0) {
        float noise = frac(52.9829189 * frac(dot(window, float2(0.06711056, 0.00583715))));
        material.rgb += (noise * 2.0 - 1.0) * composite_noise * material.a;
    }
    return saturate(material) * coverage + float4(0.0, 0.0, 0.0, outside * (1.0 - coverage));
}

float4 composite_material(float2 local, float2 window) {
    Edge edge = glass_edge(local);
    TrailPlace place;
    place.along = 0.0;
    place.across = 0.0;
    if (composite_trail_color.a <= 0.0) {
        return glass_surface(local, window, edge, place);
    }
    place = trail_place(local, edge);
    return trail_line(glass_surface(local, window, edge, place), place);
}

float3 blend_colors(float3 below, float3 above) {
    switch (composite_blend_mode) {
        case 1u:
            return below * above;
        case 2u:
            return below + above - below * above;
        default:
            return lerp(2.0 * below * above, 1.0 - 2.0 * (1.0 - below) * (1.0 - above), step(0.5, below));
    }
}

float4 effect_composite_fragment(CompositeFragmentInput input): SV_Target {
    float2 local = input.local;
    float2 window = scene_position(input.position);
    float alpha = composite_opacity * composite_mask(local);

    if (composite_mode == COMPOSITE_BACKDROP) {
        return composite_material(local, window) * alpha;
    }
    alpha *= composite_coverage(local);

    float2 texel = local - composite_texture_origin;
    float4 color;
    if (composite_has_blur != 0u) {
        float2 uv = texel * composite_blur_scale.xy;
        color = (composite_smooth & SMOOTH_LAYER) != 0u
            ? layer_smooth(t_layer_blurred, uv)
            : t_layer_blurred.SampleLevel(s_sprite, uv, 0.0);
    } else {
        color = t_layer.SampleLevel(s_sprite, texel * composite_sharp_scale, 0.0);
    }
    if (composite_has_glow != 0u) {
        float2 glow_uv = (texel - composite_glow_offset) * composite_blur_scale.zw;
        float4 glow_sample = (composite_smooth & SMOOTH_GLOW) != 0u
            ? layer_smooth(t_layer_glow, glow_uv)
            : t_layer_glow.SampleLevel(s_sprite, glow_uv, 0.0);
        float glow = glow_sample.a * composite_glow_color.a;
        color += (1.0 - color.a) * float4(composite_glow_color.rgb * glow, glow);
    }
    color *= alpha;

    if (composite_mode == COMPOSITE_BLEND) {
        float4 backdrop = backdrop_sample(window, 0.0);
        float3 above = unpremultiply(color);
        float3 mixed = lerp(above, blend_colors(unpremultiply(backdrop), above), backdrop.a);
        color.rgb = mixed * color.a;
    }
    return color;
}

cbuffer BlurParams: register(b3) {
    // Source texture coordinates per target pixel, and per tap offset along
    // the blur's axis.
    float2 blur_source_scale;
    float2 blur_step;
    // Pairs of taps folded into one bilinear sample each, as (offset, weight),
    // two to a register. Each is read on both sides of the center.
    float4 blur_taps[4];
    float blur_center_weight;
    uint blur_tap_count;
    // The last texture coordinates the source covers.
    float2 blur_source_max;
    // The first.
    float2 blur_source_min;
    // BLUR_DOWNSAMPLE draws the source at half its size with a [1 3 3 1] tent
    // on each axis; `blur_step` then holds one source texel. BLUR_PYRAMID does
    // so with a wider and rounder kernel. BLUR_PROBE writes the mean luminance
    // of the source's texture coordinates from `blur_step` over
    // `blur_source_scale`.
    uint blur_mode;
    // The mip level BLUR_PROBE reads.
    float blur_level;
};

static const uint BLUR_DOWNSAMPLE = 1u;
static const uint BLUR_PROBE = 2u;
static const uint BLUR_PYRAMID = 3u;

struct BlurFragmentInput {
    float4 position: SV_Position;
};

// One triangle that covers the viewport.
BlurFragmentInput effect_blur_vertex(uint vertex_id: SV_VertexID) {
    float2 corner = float2(float((vertex_id << 1u) & 2u), float(vertex_id & 2u));
    BlurFragmentInput output;
    output.position = float4(corner * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return output;
}

float4 blur_sample(float2 uv) {
    return t_layer.SampleLevel(s_sprite, clamp(uv, blur_source_min, blur_source_max), blur_level);
}

float4 effect_blur_fragment(BlurFragmentInput input): SV_Target {
    if (blur_mode == BLUR_PROBE) {
        float sum = 0.0;
        for (uint y = 0u; y < 8u; y++) {
            for (uint x = 0u; x < 8u; x++) {
                float4 color = blur_sample(blur_step + (float2(x, y) + 0.5) / 8.0 * blur_source_scale);
                sum += dot(unpremultiply(color), GRAYSCALE_FACTORS);
            }
        }
        return float4((sum / 64.0).xxx, 1.0);
    }
    float2 uv = input.position.xy * blur_source_scale;
    if (blur_mode == BLUR_DOWNSAMPLE) {
        // Four bilinear samples 0.75 texels off the center weigh the 4x4
        // texels around it as the tent's product.
        float2 d = 0.75 * blur_step;
        return 0.25 * (blur_sample(uv - d) + blur_sample(uv + d)
            + blur_sample(uv + float2(d.x, -d.y)) + blur_sample(uv + float2(-d.x, d.y)));
    }
    if (blur_mode == BLUR_PYRAMID) {
        // The means of four texels each, at the center, one and two target
        // pixels off along the axes and one off diagonally.
        float2 d = 2.0 * blur_step;
        float2 x = float2(d.x, 0.0);
        float2 y = float2(0.0, d.y);
        return 0.10546875 * blur_sample(uv)
            + 0.0902099609 * (blur_sample(uv - x) + blur_sample(uv + x) + blur_sample(uv - y) + blur_sample(uv + y))
            + 0.0770874023 * (blur_sample(uv - x - y) + blur_sample(uv + x - y)
                + blur_sample(uv - x + y) + blur_sample(uv + x + y))
            + 0.0563354492 * (blur_sample(uv - 2.0 * x) + blur_sample(uv + 2.0 * x)
                + blur_sample(uv - 2.0 * y) + blur_sample(uv + 2.0 * y));
    }
    float4 color = blur_sample(uv) * blur_center_weight;
    for (uint i = 0u; i < blur_tap_count; i++) {
        float4 pair = blur_taps[i >> 1u];
        float2 tap = (i & 1u) != 0u ? pair.zw : pair.xy;
        float2 offset = blur_step * tap.x;
        color += (blur_sample(uv + offset) + blur_sample(uv - offset)) * tap.y;
    }
    return color;
}
