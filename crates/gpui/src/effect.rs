//! Layer effects: a subtree drawn into a texture of its own and composited with
//! a blur, a glow, a rounded clip, a gradient mask, group opacity, a blend mode,
//! a blurred backdrop and a transform.

use std::rc::Rc;

use crate::{
    AbsoluteLength, AnyElement, App, Bounds, ContentMask, Corners, DefiniteLength, DrawOrder,
    Element, ElementId, GlobalElementId, Hsla, InspectorElementId, IntoElement, LayoutId, Pixels,
    Point, Radians, ScaledPixels, TransformationMatrix, Window, point, relative, size,
};

/// The most stops a [`LinearMask`] has.
pub const MAX_MASK_STOPS: usize = 4;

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
            backdrop: self.backdrop.map(|backdrop| PaintBackdrop {
                blur: backdrop.blur.scale(scale_factor),
                saturation: backdrop.saturation,
                black: backdrop.black,
                white: backdrop.white,
                tint: backdrop.tint,
                corner_radii: backdrop
                    .corner_radii
                    .clamp_radii_for_quad_size(bounds.size)
                    .scale(scale_factor),
                noise: backdrop.noise,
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

/// Frosted glass made of what is behind the bounds, drawn under the subtree.
/// Steps run in this order: blur, saturation, `black..white`, tint, noise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Backdrop {
    /// Standard deviation of the blur.
    pub blur: Pixels,
    /// Like CSS `saturate()`: 1 keeps the colors.
    pub saturation: f32,
    /// What black behind becomes: each channel is mapped from 0..1 to
    /// `black..white`. 0 and 1 keep the colors; `white` alone is CSS
    /// `brightness()`.
    pub black: f32,
    /// What white behind becomes.
    pub white: f32,
    /// Mixed into the material by its alpha.
    pub tint: Hsla,
    /// Corners of the material, which fills the bounds.
    pub corner_radii: Corners<Pixels>,
    /// Amplitude of a fixed per-pixel noise, in color units: 0.004 is one
    /// step of an 8-bit channel.
    pub noise: f32,
}

impl Default for Backdrop {
    fn default() -> Self {
        Self {
            blur: Pixels::ZERO,
            saturation: 1.0,
            black: 0.0,
            white: 1.0,
            tint: Hsla::transparent_black(),
            corner_radii: Corners::default(),
            noise: 0.0,
        }
    }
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
    pub saturation: f32,
    pub black: f32,
    pub white: f32,
    pub tint: Hsla,
    pub corner_radii: Corners<ScaledPixels>,
    pub noise: f32,
}

impl PaintBackdrop {
    /// How far outside the bounds the material reads what is behind.
    pub fn read_spread(&self) -> ScaledPixels {
        ScaledPixels((self.blur.0 * 3.0).ceil())
    }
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
