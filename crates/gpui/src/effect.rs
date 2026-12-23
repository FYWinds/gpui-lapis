//! Layer effects: a subtree drawn into a texture of its own and composited with
//! a blur, a glow, a rounded clip, a gradient mask, group opacity, a blend mode,
//! a blurred backdrop and a transform. Also quads filled by a fragment shader the
//! application supplies.

use std::{
    collections::HashMap,
    f32::consts::FRAC_PI_2,
    hash::{DefaultHasher, Hash, Hasher},
    rc::Rc,
    sync::{
        LazyLock, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use crate::{
    AbsoluteLength, AnyElement, App, Bounds, ContentMask, Corners, DefiniteLength, DrawOrder,
    Element, ElementId, EntityId, GlobalElementId, Hsla, InspectorElementId, IntoElement, LayoutId,
    Pixels, Point, Radians, ScaledPixels, SharedString, Size, TransformationMatrix, Window, point,
    px, relative, size,
};

/// The most stops a [`LinearMask`] has.
pub const MAX_MASK_STOPS: usize = 4;

/// How many `float4` parameters a [`CustomShader`] receives.
pub const SHADER_PARAMS: usize = 16;

/// How a subtree is composited into what is behind it.
///
/// Lengths are logical pixels and points are relative to the bounds the effect
/// is painted with. The steps follow CSS: blur and glow first, then the clip,
/// the mask, the opacity and the blend mode, all in the subtree's own
/// coordinates, and the transform last. The backdrop is drawn under the subtree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Effect {
    /// Group opacity.
    pub opacity: f32,
    /// Standard deviation of a Gaussian blur, like CSS `filter: blur()`.
    pub blur: Pixels,
    /// Scale and rotation about a point, then a translation.
    pub transform: EffectTransform,
    /// Clips the subtree to the bounds, with these corner radii.
    pub clip: Option<Corners<Pixels>>,
    /// Multiplies the subtree's alpha.
    pub mask: Option<LinearMask>,
    /// A blurred, tinted copy of the subtree drawn under it.
    pub glow: Option<Glow>,
    /// Blurs what is behind the bounds, like CSS `backdrop-filter`.
    pub backdrop: Option<Backdrop>,
    /// How the subtree's colors combine with what is behind it.
    pub blend: BlendMode,
}

impl Default for Effect {
    fn default() -> Self {
        Self {
            opacity: 1.0,
            blur: Pixels::ZERO,
            transform: EffectTransform::default(),
            clip: None,
            mask: None,
            glow: None,
            backdrop: None,
            blend: BlendMode::Normal,
        }
    }
}

impl Effect {
    /// An effect that changes nothing.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the group opacity.
    pub fn opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }

    /// Blurs the subtree with this standard deviation.
    pub fn blur(mut self, radius: Pixels) -> Self {
        self.blur = radius;
        self
    }

    /// Scales the subtree about the transform origin.
    pub fn scale(mut self, scale: f32) -> Self {
        self.transform.scale = scale;
        self
    }

    /// Rotates the subtree clockwise about the transform origin.
    pub fn rotate(mut self, angle: impl Into<Radians>) -> Self {
        self.transform.rotation = angle.into();
        self
    }

    /// Moves the subtree after scaling and rotating it.
    pub fn translate(mut self, offset: Point<Pixels>) -> Self {
        self.transform.translation = offset;
        self
    }

    /// Sets the point the subtree scales and rotates about, from the bounds'
    /// top left corner; fractions are of the bounds' size.
    pub fn origin(mut self, x: impl Into<DefiniteLength>, y: impl Into<DefiniteLength>) -> Self {
        self.transform.origin = point(x.into(), y.into());
        self
    }

    /// Clips the subtree to the bounds with these corner radii.
    pub fn clip(mut self, corner_radii: Corners<Pixels>) -> Self {
        self.clip = Some(corner_radii);
        self
    }

    /// Multiplies the subtree's alpha with a gradient.
    pub fn mask(mut self, mask: LinearMask) -> Self {
        self.mask = Some(mask);
        self
    }

    /// Draws a blurred, tinted copy of the subtree under it.
    pub fn glow(mut self, glow: Glow) -> Self {
        self.glow = Some(glow);
        self
    }

    /// Blurs what is behind the bounds.
    pub fn backdrop(mut self, backdrop: Backdrop) -> Self {
        self.backdrop = Some(backdrop);
        self
    }

    /// Combines the subtree with what is behind it in this mode.
    pub fn blend(mut self, mode: BlendMode) -> Self {
        self.blend = mode;
        self
    }

    /// Whether compositing with this effect looks the same as painting directly.
    pub fn is_identity(&self) -> bool {
        self.opacity >= 1.0
            && self.blur <= Pixels::ZERO
            && self.transform.is_identity()
            && self.clip.is_none()
            && self.mask.is_none()
            && self.glow.is_none()
            && self.backdrop.is_none()
            && self.blend == BlendMode::Normal
    }

    pub(crate) fn to_paint(
        &self,
        bounds: Bounds<Pixels>,
        content_mask: ContentMask<Pixels>,
        scale_factor: f32,
        rem_size: Pixels,
    ) -> PaintEffect {
        let resolve = |length: DefiniteLength, base: Pixels| {
            length.to_pixels(AbsoluteLength::Pixels(base), rem_size)
        };
        let origin = point(
            resolve(self.transform.origin.x, bounds.size.width),
            resolve(self.transform.origin.y, bounds.size.height),
        );
        let origin = (bounds.origin + origin).scale(scale_factor);
        let moved_origin = origin + self.transform.translation.scale(scale_factor);
        let transform = TransformationMatrix::unit()
            .translate(moved_origin)
            .rotate(self.transform.rotation)
            .scale(size(self.transform.scale, self.transform.scale))
            .translate(-origin);
        PaintEffect {
            bounds: bounds.scale(scale_factor),
            content_mask: content_mask.scale(scale_factor),
            opacity: self.opacity.clamp(0.0, 1.0),
            blur: self.blur.scale(scale_factor),
            transform,
            clip: self.clip.map(|radii| {
                radii
                    .clamp_radii_for_quad_size(bounds.size)
                    .scale(scale_factor)
            }),
            mask: self.mask.map(|mask| PaintMask {
                start: (bounds.origin + mask.start).scale(scale_factor),
                end: (bounds.origin + mask.end).scale(scale_factor),
                stops: mask.stops,
                stop_count: mask.stop_count,
            }),
            glow: self.glow.map(|glow| PaintGlow {
                color: glow.color,
                blur: glow.blur.scale(scale_factor),
                offset: glow.offset.scale(scale_factor),
            }),
            backdrop: self.backdrop.map(|backdrop| {
                // The lens reads at most to the middle of the glass, and what
                // is left of a bevel between two edges is half as wide.
                let half = match &backdrop.shapes {
                    Some(shapes) => shapes.narrowest(),
                    None => bounds.size.width.min(bounds.size.height),
                } / 2.0;
                PaintBackdrop {
                    blur: backdrop.blur.scale(scale_factor),
                    edge_blur: backdrop
                        .edge_blur
                        .unwrap_or(backdrop.blur)
                        .scale(scale_factor),
                    saturation: backdrop.saturation,
                    black: backdrop.black,
                    white: backdrop.white,
                    compression: backdrop.compression,
                    surroundings: backdrop.surroundings.map(|surroundings| PaintSurroundings {
                        blur: surroundings.blur.scale(scale_factor),
                        darken: surroundings.darken,
                        lighten: surroundings.lighten,
                    }),
                    tint: backdrop.tint,
                    corner_radii: backdrop
                        .corner_radii
                        .clamp_radii_for_quad_size(bounds.size)
                        .scale(scale_factor),
                    shapes: backdrop
                        .shapes
                        .map(|shapes| shapes.to_paint(bounds.origin, scale_factor)),
                    refraction: backdrop.refraction.map(|refraction| PaintRefraction {
                        depth: refraction.depth.min(half).scale(scale_factor),
                        distance: refraction.distance.min(half).scale(scale_factor),
                    }),
                    mirror: backdrop.mirror.map(|mirror| PaintMirror {
                        width: mirror.width.min(half / 2.0).scale(scale_factor),
                        depth: mirror.depth.min(half).scale(scale_factor),
                        distance: mirror.distance.min(half).scale(scale_factor),
                    }),
                    trail: backdrop
                        .trail
                        .map(|trail| trail.to_paint(bounds, backdrop.corner_radii, scale_factor)),
                    rim: backdrop.rim.map(|rim| PaintRim {
                        key_angle: rim.key_angle,
                        key: rim.key,
                        fill_angle: rim.fill_angle,
                        fill: rim.fill,
                        spread: rim.spread,
                        width: rim.width.scale(scale_factor),
                        glow_width: rim.glow_width.min(half).scale(scale_factor),
                        glow: rim.glow,
                        response: rim.response,
                        saturation: rim.saturation,
                        gain: rim.gain,
                        lift: rim.lift,
                    }),
                    outline: backdrop.outline.map(|outline| PaintOutline {
                        width: outline.width.scale(scale_factor),
                        opacity: outline.opacity,
                        lit_opacity: outline.lit_opacity,
                    }),
                    bleed: backdrop.bleed.map(|bleed| PaintBleed {
                        distance: bleed.distance.scale(scale_factor),
                        width: bleed.width.scale(scale_factor),
                        blur: bleed.blur.scale(scale_factor),
                        strength: bleed.strength,
                    }),
                    shadow: backdrop.shadow.map(|shadow| PaintBackdropShadow {
                        offset: shadow.offset.scale(scale_factor),
                        blur: shadow.blur.scale(scale_factor),
                        opacity: shadow.opacity,
                    }),
                    touch: backdrop.touch.map(|touch| PaintTouch {
                        position: touch.position.scale(scale_factor),
                        radius: touch.radius.scale(scale_factor),
                        strength: touch.strength,
                    }),
                    probe: backdrop.probe,
                    noise: backdrop.noise,
                }
            }),
            blend: self.blend,
        }
    }
}

/// Scale and rotation about `origin`, then a translation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectTransform {
    /// The fixed point of scaling and rotation, from the bounds' top left
    /// corner. The center by default, as in CSS.
    pub origin: Point<DefiniteLength>,
    /// Uniform scale.
    pub scale: f32,
    /// Clockwise rotation.
    pub rotation: Radians,
    /// Applied after scaling and rotating.
    pub translation: Point<Pixels>,
}

impl Default for EffectTransform {
    fn default() -> Self {
        Self {
            origin: point(relative(0.5), relative(0.5)),
            scale: 1.0,
            rotation: Radians(0.0),
            translation: Point::default(),
        }
    }
}

impl EffectTransform {
    fn is_identity(&self) -> bool {
        self.scale == 1.0 && self.rotation.0 == 0.0 && self.translation == Point::default()
    }
}

/// An alpha mask that changes along a line, like CSS
/// `mask-image: linear-gradient(..)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearMask {
    /// Where offset 0 is, relative to the bounds.
    pub start: Point<Pixels>,
    /// Where offset 1 is, relative to the bounds.
    pub end: Point<Pixels>,
    stops: [MaskStop; MAX_MASK_STOPS],
    stop_count: u32,
}

impl LinearMask {
    /// A mask from `start` to `end` through up to [`MAX_MASK_STOPS`] stops in
    /// increasing offset. Before the first stop and after the last the mask
    /// keeps their alpha.
    pub fn new(start: Point<Pixels>, end: Point<Pixels>, stops: &[MaskStop]) -> Self {
        debug_assert!(
            !stops.is_empty() && stops.len() <= MAX_MASK_STOPS,
            "a mask has one to {MAX_MASK_STOPS} stops"
        );
        let stop_count = stops.len().min(MAX_MASK_STOPS);
        let mut array = [MaskStop::default(); MAX_MASK_STOPS];
        array[..stop_count].copy_from_slice(&stops[..stop_count]);
        Self {
            start,
            end,
            stops: array,
            stop_count: stop_count as u32,
        }
    }
}

/// A point of a [`LinearMask`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MaskStop {
    /// Position between the mask's start (0) and end (1).
    pub offset: f32,
    /// Alpha the subtree is multiplied with there.
    pub alpha: f32,
}

/// Shorthand for a [`MaskStop`].
pub fn mask_stop(offset: f32, alpha: f32) -> MaskStop {
    MaskStop { offset, alpha }
}

/// A blurred copy of the subtree in one color, drawn under it, like CSS
/// `text-shadow` and `drop-shadow()`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glow {
    /// Multiplies the subtree's alpha.
    pub color: Hsla,
    /// Standard deviation of the blur.
    pub blur: Pixels,
    /// Moves the copy.
    pub offset: Point<Pixels>,
}

/// A glass material made of what is behind the bounds, drawn under the
/// subtree. Its corners are continuous: their curvature sets in gradually.
/// Steps run in this order: refraction, blur, `compression`, saturation,
/// `black..white`, tint, surroundings, bleeding in from outside, the light on
/// the rim, that of the trail, touch light, noise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Backdrop {
    /// Standard deviation of the blur.
    pub blur: Pixels,
    /// The blur at the edge: it changes from this to `blur` across the depth
    /// of the refraction. `None` blurs the edge as the middle.
    pub edge_blur: Option<Pixels>,
    /// Like CSS `saturate()`: 1 keeps the colors.
    pub saturation: f32,
    /// What black behind becomes: each channel is mapped from 0..1 to
    /// `black..white`. 0 and 1 keep the colors; `white` alone is CSS
    /// `brightness()`.
    pub black: f32,
    /// What white behind becomes.
    pub white: f32,
    /// Takes this share of their luminance times itself off light colors before
    /// they are mapped, from 0 to 0.5: at 0.5 white is halved while dark colors
    /// stay as they are. Holds back what is light behind dark glass.
    pub compression: f32,
    /// Answers to how light a wide area around each point is.
    pub surroundings: Option<Surroundings>,
    /// Mixed into the material by its alpha, under the edge lighting. A
    /// translucent quad in the subtree would cover the lighting instead.
    pub tint: Hsla,
    /// Corners of the material, which fills the bounds; ignored with `shapes`.
    pub corner_radii: Corners<Pixels>,
    /// Several pieces drawn as one, flowing together where they are close.
    pub shapes: Option<GlassShapes>,
    /// Bending near the edge.
    pub refraction: Option<Refraction>,
    /// A narrow mirror image right at the edge.
    pub mirror: Option<Mirror>,
    /// Light on the edge.
    pub rim: Option<Rim>,
    /// A dark line around the edge.
    pub outline: Option<Outline>,
    /// Light colors just outside the edge spilling onto it.
    pub bleed: Option<Bleed>,
    /// A shadow around the material.
    pub shadow: Option<BackdropShadow>,
    /// Light spreading from a point, as when the glass is pressed.
    pub touch: Option<Touch>,
    /// A line of light along the upper edge that shines into the glass; ignored
    /// with `shapes`.
    pub trail: Option<LightTrail>,
    /// Measures how light what is behind is; see [`BackdropProbe`].
    pub probe: Option<ProbeId>,
    /// Amplitude of a fixed per-pixel noise, in color units: 0.004 is one
    /// step of an 8-bit channel.
    pub noise: f32,
}

impl Default for Backdrop {
    fn default() -> Self {
        Self {
            blur: Pixels::ZERO,
            edge_blur: None,
            saturation: 1.0,
            black: 0.0,
            white: 1.0,
            compression: 0.0,
            surroundings: None,
            tint: Hsla::transparent_black(),
            corner_radii: Corners::default(),
            shapes: None,
            refraction: None,
            mirror: None,
            rim: None,
            outline: None,
            bleed: None,
            shadow: None,
            touch: None,
            trail: None,
            probe: None,
            noise: 0.0,
        }
    }
}

/// How the material follows the luminance of what is behind it, averaged over
/// a wide area. Text on dark glass stays readable over a white picture when the
/// glass darkens there, while a single white letter still shows through.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Surroundings {
    /// Standard deviation of the blur that averages them.
    pub blur: Pixels,
    /// How much of its light the material loses in white surroundings.
    pub darken: f32,
    /// How much of what it lacks to white it gains in black ones.
    pub lighten: f32,
}

/// Refraction through a bevel shaped like a quarter circle: at `x` of its
/// `depth` in from the edge, what is behind is read `1 - sqrt((2 - x) * x)`
/// times `distance` further inside. Both are at most half the glass's smaller
/// side. With a `distance` over a quarter of `depth`, what is behind the bevel
/// is visibly drawn out; [`Mirror`] is for a strong effect right at the edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Refraction {
    /// Width of the bevel.
    pub depth: Pixels,
    /// The displacement at the very edge.
    pub distance: Pixels,
}

/// A strip along the edge that shows a compressed mirror image of what is
/// further inside, as the steepest part of a bevel does. It is read as with a
/// [`Refraction`] of this `depth` and `distance`, and fades into the rest over
/// the inner part of `width`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mirror {
    #[expect(missing_docs)]
    pub width: Pixels,
    #[expect(missing_docs)]
    pub depth: Pixels,
    #[expect(missing_docs)]
    pub distance: Pixels,
}

/// Light that the edge catches from two sides: a sharp line right at the edge
/// and a glow that fades further in. It changes the colors of the glass rather
/// than painting over them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rim {
    /// Where the main light comes from: 0 is above, clockwise.
    pub key_angle: Radians,
    /// Strength of the main light, from 0 to 1.
    pub key: f32,
    /// Where the second light comes from.
    pub fill_angle: Radians,
    /// Strength of the second light.
    pub fill: f32,
    /// The cosine of the angle to the light from which on an edge catches
    /// some of it; negative values light edges that face away.
    pub spread: f32,
    /// Width of the line.
    pub width: Pixels,
    /// How far in the glow reaches.
    pub glow_width: Pixels,
    /// Strength of the glow at the edge as a share of the line's.
    pub glow: f32,
    /// Holds back weak light: 0 is linear, higher values need more light for
    /// the same effect.
    pub response: f32,
    /// Saturation of the colors in full light, 1 keeps them.
    pub saturation: f32,
    /// What the colors are multiplied with in full light.
    pub gain: f32,
    /// What is added to them.
    pub lift: f32,
}

/// A black line right outside the edge, which sets the glass off from what is
/// around it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outline {
    #[expect(missing_docs)]
    pub width: Pixels,
    #[expect(missing_docs)]
    pub opacity: f32,
    /// Its opacity where the edge faces one of the lights of the [`Rim`].
    pub lit_opacity: f32,
}

/// Colors just outside the edge spilling onto the material: what is
/// `distance` outside, blurred, is mixed in within `width` of the edge, the more
/// the lighter it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bleed {
    #[expect(missing_docs)]
    pub distance: Pixels,
    #[expect(missing_docs)]
    pub width: Pixels,
    /// Standard deviation of the blur.
    pub blur: Pixels,
    #[expect(missing_docs)]
    pub strength: f32,
}

/// A Gaussian shadow around the material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BackdropShadow {
    #[expect(missing_docs)]
    pub offset: Point<Pixels>,
    /// Standard deviation of its blur.
    pub blur: Pixels,
    #[expect(missing_docs)]
    pub opacity: f32,
}

/// Light spreading from `position`, in window coordinates as pointer events
/// give it, over `radius`, mixed toward white by `strength`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Touch {
    #[expect(missing_docs)]
    pub position: Point<Pixels>,
    #[expect(missing_docs)]
    pub radius: Pixels,
    #[expect(missing_docs)]
    pub strength: f32,
}

/// A line of light that runs along the inside of the upper edge, from the lower
/// end of its left corner to that of its right one, up to a bright head. It
/// throws a halo around itself and a wide glow into the glass, under what the
/// subtree draws.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightTrail {
    /// How far along its way the head is, from 0 to 1.
    pub at: f32,
    /// How much of its way the head covers in a second. While it is not zero
    /// the window presents frames for it without the view redrawing.
    pub rate: f32,
    #[expect(missing_docs)]
    pub color: Hsla,
    /// What the line turns into over the last `fade` before the head.
    pub tip: Hsla,
    #[expect(missing_docs)]
    pub fade: Pixels,
    /// The rest of the way.
    pub groove: Hsla,
    /// Of all of it.
    pub opacity: f32,
    /// Width of the line.
    pub width: Pixels,
    /// Radius of the head, which is white.
    pub head: Pixels,
    /// Standard deviation of the halo.
    pub halo: Pixels,
    #[expect(missing_docs)]
    pub halo_opacity: f32,
    /// How far around the head the glow reaches in the glass.
    pub reach: Size<Pixels>,
    #[expect(missing_docs)]
    pub glow: f32,
    /// How much the glow adds to what is dark.
    pub lift: f32,
    /// How bright it makes anything at most, for text on the glass to stay
    /// readable.
    pub ceiling: f32,
    /// How much it colors what is light.
    pub shade: f32,
    /// A point of the way that is marked with a dot.
    pub mark: Option<f32>,
}

impl LightTrail {
    /// How far inside the edge the middle of a line of this `width` runs.
    pub fn inset(width: Pixels) -> Pixels {
        width / 2.0 + px(0.25)
    }

    fn to_paint(
        self,
        bounds: Bounds<Pixels>,
        radii: Corners<Pixels>,
        scale_factor: f32,
    ) -> PaintLightTrail {
        let radii = radii.clamp_radii_for_quad_size(bounds.size);
        let inset = Self::inset(self.width);
        let quarter = |radius: Pixels| (radius - inset).max(Pixels::ZERO) * FRAC_PI_2;
        let length = quarter(radii.top_left)
            + quarter(radii.top_right)
            + (bounds.size.width - radii.top_left - radii.top_right);
        PaintLightTrail {
            along: (length * self.at.clamp(0.0, 1.0)).scale(scale_factor),
            speed: (length * self.rate).scale(scale_factor),
            length: length.scale(scale_factor),
            inset: inset.scale(scale_factor),
            color: self.color,
            tip: self.tip,
            fade: self.fade.scale(scale_factor),
            groove: self.groove,
            opacity: self.opacity,
            width: self.width.scale(scale_factor),
            head: self.head.scale(scale_factor),
            halo: self.halo.scale(scale_factor),
            halo_opacity: self.halo_opacity,
            reach: self.reach.scale(scale_factor),
            glow: self.glow,
            lift: self.lift,
            ceiling: self.ceiling,
            shade: self.shade,
            mark: self.mark.map(|at| (length * at).scale(scale_factor)),
            painted_at: Duration::ZERO,
        }
    }
}

/// The most pieces in a [`GlassShapes`].
pub const MAX_GLASS_SHAPES: usize = 8;

/// A piece of a [`GlassShapes`]: a rounded rectangle relative to the bounds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GlassShape {
    #[expect(missing_docs)]
    pub bounds: Bounds<Pixels>,
    #[expect(missing_docs)]
    pub corner_radius: Pixels,
}

/// Pieces of glass drawn as one material: their distance fields join with a
/// smooth minimum, so pieces closer than about `smoothness` flow together and
/// pull apart like drops. Moving or resizing a piece morphs it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlassShapes {
    shapes: [GlassShape; MAX_GLASS_SHAPES],
    count: usize,
    /// How far the union reaches between pieces.
    pub smoothness: Pixels,
}

impl GlassShapes {
    /// Up to [`MAX_GLASS_SHAPES`] pieces; the rest are dropped.
    pub fn new(smoothness: Pixels, shapes: &[GlassShape]) -> Self {
        debug_assert!(
            shapes.len() <= MAX_GLASS_SHAPES,
            "at most {MAX_GLASS_SHAPES} pieces"
        );
        let count = shapes.len().min(MAX_GLASS_SHAPES);
        let mut array = [GlassShape::default(); MAX_GLASS_SHAPES];
        array[..count].copy_from_slice(&shapes[..count]);
        Self {
            shapes: array,
            count,
            smoothness,
        }
    }

    /// The pieces.
    pub fn shapes(&self) -> &[GlassShape] {
        &self.shapes[..self.count]
    }

    /// The smallest side of any piece.
    fn narrowest(&self) -> Pixels {
        self.shapes()
            .iter()
            .map(|shape| shape.bounds.size.width.min(shape.bounds.size.height))
            .min()
            .unwrap_or_default()
    }

    fn to_paint(&self, origin: Point<Pixels>, scale_factor: f32) -> PaintGlassShapes {
        let mut bounds = [Bounds::default(); MAX_GLASS_SHAPES];
        let mut radii = [ScaledPixels(0.0); MAX_GLASS_SHAPES];
        for (index, shape) in self.shapes().iter().enumerate() {
            bounds[index] =
                Bounds::new(origin + shape.bounds.origin, shape.bounds.size).scale(scale_factor);
            let half = shape.bounds.size.width.min(shape.bounds.size.height) / 2.0;
            let radius = shape.corner_radius.min(half).max(Pixels::ZERO);
            radii[index] = radius.scale(scale_factor);
        }
        PaintGlassShapes {
            bounds,
            radii,
            count: self.count,
            smoothness: self.smoothness.scale(scale_factor),
        }
    }
}

/// Names a [`BackdropProbe`] in a [`Backdrop`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProbeId(u64);

/// The last measurement of each live probe.
static PROBES: LazyLock<Mutex<HashMap<ProbeId, ProbeReading>>> = LazyLock::new(Default::default);
static NEXT_PROBE: AtomicU64 = AtomicU64::new(1);

#[derive(Default)]
struct ProbeReading {
    luminance: Option<f32>,
    /// The views that read the luminance since it last changed.
    readers: Vec<EntityId>,
}

/// Measures how light what is behind a [`Backdrop`] is. The renderer averages
/// the blurred backdrop when it draws a frame, and the mean arrives a frame or
/// two later, without waiting for the GPU. When it moved, the views that read
/// it draw again, so the app can recolor what is on the glass. A still frame
/// stays still.
#[derive(Debug)]
pub struct BackdropProbe {
    id: ProbeId,
}

impl BackdropProbe {
    /// A probe that has measured nothing yet.
    pub fn new() -> Self {
        let id = ProbeId(NEXT_PROBE.fetch_add(1, Ordering::Relaxed));
        PROBES
            .lock()
            .expect("probe registry poisoned")
            .insert(id, ProbeReading::default());
        Self { id }
    }

    /// What to put in [`Backdrop::probe`].
    pub fn id(&self) -> ProbeId {
        self.id
    }

    /// The last measured mean luminance behind the material, from 0 to 1
    /// (Rec. 709 weights on sRGB values). The view being drawn in `window`
    /// draws again when it moves.
    pub fn luminance(&self, window: &Window) -> Option<f32> {
        let mut probes = PROBES.lock().expect("probe registry poisoned");
        let reading = probes.get_mut(&self.id)?;
        if let Some(view) = window.drawn_view()
            && !reading.readers.contains(&view)
        {
            reading.readers.push(view);
        }
        reading.luminance
    }
}

impl Default for BackdropProbe {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for BackdropProbe {
    fn drop(&mut self) {
        PROBES
            .lock()
            .expect("probe registry poisoned")
            .remove(&self.id);
    }
}

/// Records a renderer's measurement for `id`. When it moved by more than 0.01
/// since the value last kept, returns the views that have to draw again.
pub(crate) fn record_backdrop_luminance(id: ProbeId, luminance: f32) -> Vec<EntityId> {
    let mut probes = PROBES.lock().expect("probe registry poisoned");
    let Some(reading) = probes.get_mut(&id) else {
        return Vec::new();
    };
    if reading
        .luminance
        .is_some_and(|kept| (kept - luminance).abs() <= 0.01)
    {
        return Vec::new();
    }
    reading.luminance = Some(luminance);
    std::mem::take(&mut reading.readers)
}

/// How a layer's colors combine with what is behind it, as in CSS
/// `mix-blend-mode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum BlendMode {
    /// Drawn over.
    #[default]
    Normal = 0,
    /// Darkens.
    Multiply = 1,
    /// Lightens.
    Screen = 2,
    /// Multiply or screen depending on what is behind.
    Overlay = 3,
}

/// An [`Effect`] in device pixels, as recorded in a scene.
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs)]
pub struct PaintEffect {
    /// The layer's box: the clip and the backdrop fill it.
    pub bounds: Bounds<ScaledPixels>,
    /// Clips the composited layer.
    pub content_mask: ContentMask<ScaledPixels>,
    pub opacity: f32,
    pub blur: ScaledPixels,
    /// From the subtree's coordinates to the coordinates it is composited in.
    pub transform: TransformationMatrix,
    pub clip: Option<Corners<ScaledPixels>>,
    pub mask: Option<PaintMask>,
    pub glow: Option<PaintGlow>,
    pub backdrop: Option<PaintBackdrop>,
    pub blend: BlendMode,
}

impl PaintEffect {
    pub(crate) fn trail(&self) -> Option<&PaintLightTrail> {
        self.backdrop.as_ref()?.trail.as_ref()
    }

    /// Whether the layer is composited with what is behind it, rather than
    /// drawn over it.
    pub fn reads_backdrop(&self) -> bool {
        self.backdrop.is_some() || self.blend != BlendMode::Normal
    }

    /// Where the layer's box lands once transformed.
    pub fn transformed_bounds(&self) -> Bounds<ScaledPixels> {
        self.transform.transform_bounds(self.bounds)
    }

    /// How far blur and glow carry the subtree's pixels, plus one pixel that
    /// keeps transparent texels around it for bilinear sampling.
    pub(crate) fn spread(&self) -> ScaledPixels {
        let blur = (self.blur.0 * 3.0).ceil();
        let glow = self.glow.map_or(0.0, |glow| {
            (glow.blur.0 * 3.0).ceil() + glow.offset.x.0.abs().max(glow.offset.y.0.abs()).ceil()
        });
        ScaledPixels(blur.max(glow) + 1.0)
    }

    /// The part of the subtree, in its own coordinates, that can show once
    /// blurred, transformed and clipped by `content_mask`: the subtree is
    /// clipped to it instead of the mask, which applies to the composited layer.
    /// `None` when the transform flattens the layer.
    pub(crate) fn subtree_clip(&self) -> Option<Bounds<ScaledPixels>> {
        let inverse = invert(&self.transform)?;
        Some(
            inverse
                .transform_bounds(self.content_mask.bounds)
                .dilate(self.spread()),
        )
    }
}

/// A [`LinearMask`] in device pixels.
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs)]
pub struct PaintMask {
    pub start: Point<ScaledPixels>,
    pub end: Point<ScaledPixels>,
    pub stops: [MaskStop; MAX_MASK_STOPS],
    pub stop_count: u32,
}

/// A [`Glow`] in device pixels.
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs)]
pub struct PaintGlow {
    pub color: Hsla,
    pub blur: ScaledPixels,
    pub offset: Point<ScaledPixels>,
}

/// A [`Backdrop`] in device pixels.
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs)]
pub struct PaintBackdrop {
    pub blur: ScaledPixels,
    pub edge_blur: ScaledPixels,
    pub saturation: f32,
    pub black: f32,
    pub white: f32,
    pub compression: f32,
    pub surroundings: Option<PaintSurroundings>,
    pub tint: Hsla,
    pub corner_radii: Corners<ScaledPixels>,
    pub shapes: Option<PaintGlassShapes>,
    pub refraction: Option<PaintRefraction>,
    pub mirror: Option<PaintMirror>,
    pub rim: Option<PaintRim>,
    pub outline: Option<PaintOutline>,
    pub bleed: Option<PaintBleed>,
    pub shadow: Option<PaintBackdropShadow>,
    pub touch: Option<PaintTouch>,
    pub trail: Option<PaintLightTrail>,
    pub probe: Option<ProbeId>,
    pub noise: f32,
}

impl PaintBackdrop {
    /// How far outside the bounds what is behind can be made out in the material.
    pub fn visible_spread(&self) -> ScaledPixels {
        ScaledPixels((self.blur.0.max(self.edge_blur.0) * 3.0).ceil())
    }

    /// How far outside the bounds the material reads what is behind. Wide
    /// averages don't need all that counts towards them.
    pub fn read_spread(&self) -> ScaledPixels {
        let surroundings = self.surroundings.map_or(0.0, |it| it.blur.0);
        let bleed = self.bleed.map_or(0.0, |it| it.distance.0 + it.blur.0);
        ScaledPixels(self.visible_spread().0.max(surroundings.max(bleed).ceil()))
    }

    /// The widest blur of what is behind.
    pub fn widest_blur(&self) -> ScaledPixels {
        let surroundings = self.surroundings.map_or(0.0, |it| it.blur.0);
        let bleed = self.bleed.map_or(0.0, |bleed| bleed.blur.0);
        ScaledPixels(
            self.blur
                .0
                .max(self.edge_blur.0)
                .max(surroundings)
                .max(bleed),
        )
    }

    /// How far outside the bounds the shadow, the outline and the trail's halo
    /// reach.
    pub fn outer_spread(&self) -> ScaledPixels {
        let shadow = self.shadow.map_or(0.0, |shadow| {
            // The shader's Gaussian ends two times the square root of two
            // deviations out.
            shadow.offset.x.0.abs().max(shadow.offset.y.0.abs()) + shadow.blur.0 * 2.83
        });
        let outline = self.outline.map_or(0.0, |outline| outline.width.0 + 1.0);
        let trail = self
            .trail
            .map_or(0.0, |trail| trail.head.0 + trail.halo.0 * 9.0);
        ScaledPixels(shadow.max(outline).max(trail).ceil())
    }
}

/// [`Surroundings`] in device pixels.
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs)]
pub struct PaintSurroundings {
    pub blur: ScaledPixels,
    pub darken: f32,
    pub lighten: f32,
}

/// [`GlassShapes`] in device pixels and window coordinates.
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs)]
pub struct PaintGlassShapes {
    pub bounds: [Bounds<ScaledPixels>; MAX_GLASS_SHAPES],
    pub radii: [ScaledPixels; MAX_GLASS_SHAPES],
    pub count: usize,
    pub smoothness: ScaledPixels,
}

/// A [`Refraction`] in device pixels.
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs)]
pub struct PaintRefraction {
    pub depth: ScaledPixels,
    pub distance: ScaledPixels,
}

/// A [`Mirror`] in device pixels.
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs)]
pub struct PaintMirror {
    pub width: ScaledPixels,
    pub depth: ScaledPixels,
    pub distance: ScaledPixels,
}

/// A [`LightTrail`] in device pixels, for the frame being presented.
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs)]
pub struct PaintLightTrail {
    /// How far along its way the head is.
    pub along: ScaledPixels,
    /// The whole way.
    pub length: ScaledPixels,
    pub inset: ScaledPixels,
    pub color: Hsla,
    pub tip: Hsla,
    pub fade: ScaledPixels,
    pub groove: Hsla,
    pub opacity: f32,
    pub width: ScaledPixels,
    pub head: ScaledPixels,
    pub halo: ScaledPixels,
    pub halo_opacity: f32,
    pub reach: Size<ScaledPixels>,
    pub glow: f32,
    pub lift: f32,
    pub ceiling: f32,
    pub shade: f32,
    pub mark: Option<ScaledPixels>,
    /// In a second.
    pub(crate) speed: ScaledPixels,
    /// When `along` was current, on the window's animation clock.
    pub(crate) painted_at: Duration,
}

impl PaintLightTrail {
    /// How far the head may move between two frames: less can't be seen.
    const STEP: f32 = 0.2;

    pub(crate) fn frame_interval(&self) -> Option<Duration> {
        (self.speed.0 > 0.0 && self.along < self.length)
            .then(|| Duration::from_secs_f32((Self::STEP / self.speed.0).min(1.0)))
    }

    pub(crate) fn advance(&mut self, elapsed: Duration) {
        let since_paint = elapsed.saturating_sub(self.painted_at).as_secs_f32();
        let along = self.along.0 + self.speed.0 * since_paint;
        self.along = ScaledPixels(along.min(self.length.0));
        self.painted_at = elapsed;
    }
}

/// A [`Rim`] in device pixels.
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs)]
pub struct PaintRim {
    pub key_angle: Radians,
    pub key: f32,
    pub fill_angle: Radians,
    pub fill: f32,
    pub spread: f32,
    pub width: ScaledPixels,
    pub glow_width: ScaledPixels,
    pub glow: f32,
    pub response: f32,
    pub saturation: f32,
    pub gain: f32,
    pub lift: f32,
}

/// An [`Outline`] in device pixels.
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs)]
pub struct PaintOutline {
    pub width: ScaledPixels,
    pub opacity: f32,
    pub lit_opacity: f32,
}

/// A [`Bleed`] in device pixels.
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs)]
pub struct PaintBleed {
    pub distance: ScaledPixels,
    pub width: ScaledPixels,
    pub blur: ScaledPixels,
    pub strength: f32,
}

/// A [`BackdropShadow`] in device pixels.
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs)]
pub struct PaintBackdropShadow {
    pub offset: Point<ScaledPixels>,
    pub blur: ScaledPixels,
    pub opacity: f32,
}

/// A [`Touch`] in device pixels and window coordinates.
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs)]
pub struct PaintTouch {
    pub position: Point<ScaledPixels>,
    pub radius: ScaledPixels,
    pub strength: f32,
}

/// Where an effect layer is composited among the primitives of a scene.
#[derive(Clone, Copy, Debug)]
pub struct EffectLayer {
    /// The layer's place in the drawing order.
    pub order: DrawOrder,
    /// Index of the layer's content in the frame's [`crate::Scene::effect_contents`].
    pub content: usize,
    /// What the composited layer covers or reads, in the coordinates it is
    /// composited in.
    pub bounds: Bounds<ScaledPixels>,
    /// Clips the composited layer.
    pub content_mask: ContentMask<ScaledPixels>,
}

/// What an effect layer draws and how.
pub struct EffectContent {
    /// The subtree's primitives, in window coordinates.
    pub scene: crate::Scene,
    /// How the layer is composited.
    pub effect: Rc<PaintEffect>,
    /// The part of the subtree drawn into the layer's texture, in whole device
    /// pixels and window coordinates. Empty when only the backdrop is drawn.
    pub texture_bounds: Bounds<ScaledPixels>,
}

/// A fragment shader the application supplies.
///
/// On Windows the source is HLSL (shader model 4.1) defining
/// `float4 shade(ShaderInput input)`, which returns a color in sRGB with
/// straight alpha. gpui declares `ShaderInput` (`position` and `size` in device
/// pixels relative to the bounds, `uv` from 0 to 1, `time` in seconds) and
/// `float4 params[16]`. Other platforms don't draw it.
#[derive(Clone, Debug)]
pub struct CustomShader {
    id: u64,
    source: SharedString,
}

impl CustomShader {
    /// Wraps HLSL source. Shaders with the same source are compiled once.
    pub fn new(source: impl Into<SharedString>) -> Self {
        let source = source.into();
        let mut hasher = DefaultHasher::new();
        source.hash(&mut hasher);
        Self {
            id: hasher.finish(),
            source,
        }
    }

    /// Identifies the source.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The HLSL source.
    pub fn source(&self) -> &str {
        &self.source
    }
}

/// What a [`CustomShader`] reads besides the pixel position.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShaderUniforms {
    /// Free parameters, the shader's `params`.
    pub params: [[f32; 4]; SHADER_PARAMS],
    /// The shader's `time`, in seconds, when the quad is painted.
    pub time: f32,
    /// How fast `time` advances by itself, in seconds per second. While it is
    /// not zero the window presents every frame without the view redrawing.
    pub time_rate: f32,
}

/// A quad filled by a [`CustomShader`].
#[derive(Clone, Debug)]
#[expect(missing_docs)]
pub struct PaintShader {
    pub order: DrawOrder,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    pub opacity: f32,
    pub shader: CustomShader,
    pub params: [[f32; 4]; SHADER_PARAMS],
    /// The shader's `time` for the frame being presented.
    pub time: f32,
    pub(crate) time_rate: f32,
    /// When `time` was current, on the window's animation clock.
    pub(crate) painted_at: Duration,
}

impl PaintShader {
    pub(crate) fn advance(&mut self, elapsed: Duration) {
        if self.time_rate != 0.0 {
            let since_paint = elapsed.saturating_sub(self.painted_at).as_secs_f32();
            self.time += self.time_rate * since_paint;
            self.painted_at = elapsed;
        }
    }
}

impl From<PaintShader> for crate::Primitive {
    fn from(shader: PaintShader) -> Self {
        crate::Primitive::Shader(Rc::new(shader))
    }
}

/// Paints `child` into a layer that is composited with `effect`. The layer's
/// bounds are the child's.
///
/// Hit testing ignores the effect's transform.
pub fn with_effect(child: impl IntoElement, effect: Effect) -> WithEffect {
    WithEffect {
        child: child.into_any_element(),
        effect,
    }
}

/// An element that composites its child with an [`Effect`].
pub struct WithEffect {
    child: AnyElement,
    effect: Effect,
}

impl Element for WithEffect {
    type RequestLayoutState = ();
    type PrepaintState = ();

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, ()) {
        (self.child.request_layout(window, cx), ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) {
        let child = &mut self.child;
        window.prepaint_effect(bounds, &self.effect, |window| child.prepaint(window, cx));
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut (),
        _prepaint: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) {
        let child = &mut self.child;
        window.paint_effect(bounds, &self.effect, |window| child.paint(window, cx));
    }
}

/// The inverse of an affine transformation, if it has one.
pub(crate) fn invert(matrix: &TransformationMatrix) -> Option<TransformationMatrix> {
    let [[a, b], [c, d]] = matrix.rotation_scale;
    let determinant = a * d - b * c;
    if determinant.abs() < 1e-6 {
        return None;
    }
    let rotation_scale = [
        [d / determinant, -b / determinant],
        [-c / determinant, a / determinant],
    ];
    let [x, y] = matrix.translation;
    Some(TransformationMatrix {
        rotation_scale,
        translation: [
            -(rotation_scale[0][0] * x + rotation_scale[0][1] * y),
            -(rotation_scale[1][0] * x + rotation_scale[1][1] * y),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::px;

    #[test]
    fn inverse_undoes_scale_rotation_and_translation() {
        let effect = Effect::new()
            .origin(px(10.), px(20.))
            .scale(0.5)
            .rotate(Radians(0.7))
            .translate(point(px(3.), px(-4.)));
        let paint = effect.to_paint(
            Bounds::new(point(px(100.), px(50.)), size(px(40.), px(30.))),
            ContentMask::default(),
            1.5,
            px(16.),
        );
        let inverse = invert(&paint.transform).unwrap();
        let probe = point(px(123.), px(-45.));
        let back = inverse.apply(paint.transform.apply(probe));
        assert!((back.x.0 - probe.x.0).abs() < 1e-3 && (back.y.0 - probe.y.0).abs() < 1e-3);
    }
}
