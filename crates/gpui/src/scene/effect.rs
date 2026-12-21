//! Effect layers in a scene: what is painted between [`Scene::push_effect`] and
//! [`Scene::pop_effect`] goes into a scene of its own, which the root scene of
//! the frame keeps and the renderer draws into a texture.

use std::rc::Rc;

use crate::{Bounds, EffectContent, EffectLayer, PaintEffect, Point, ScaledPixels, point, size};

use super::{PaintOperation, Primitive, Scene};

/// The largest side of a layer texture, in device pixels.
const MAX_TEXTURE_SIDE: f32 = 8192.0;

impl Scene {
    /// Starts an effect layer. Until the matching [`Self::pop_effect`],
    /// primitives and layers go into the layer.
    pub fn push_effect(&mut self, effect: impl Into<Rc<PaintEffect>>) {
        let effect = effect.into();
        self.paint_operations
            .push(PaintOperation::PushEffect(effect.clone()));
        self.open_effects.push(EffectContent {
            scene: Scene::default(),
            effect,
            texture_bounds: Bounds::default(),
        });
    }

    /// Ends the innermost effect layer and inserts it where it was started.
    pub fn pop_effect(&mut self) {
        let Some(mut content) = self.open_effects.pop() else {
            debug_assert!(false, "unbalanced effect layers");
            return;
        };
        content.scene.finish();
        let covered = layer_bounds(&mut content);
        let primitive = Primitive::Effect(EffectLayer {
            order: 0,
            content: self.effect_contents.len(),
            bounds: covered.unwrap_or_default(),
            content_mask: content.effect.content_mask,
        });
        if covered.is_some() {
            self.effect_contents.push(content);
            if self.open_effects.is_empty() {
                if self.try_insert_primitive(primitive.clone()) {
                    return;
                }
            } else {
                self.innermost().try_insert_primitive(primitive.clone());
            }
        }
        // Replaying the frame ends the layer at this operation, so it is
        // recorded even when the layer draws nothing.
        self.paint_operations
            .push(PaintOperation::Primitive(primitive));
    }

    /// What the frame's effect layers draw, each layer after the layers inside
    /// it. Only the root scene of a frame has any.
    pub fn effect_contents(&self) -> &[EffectContent] {
        &self.effect_contents
    }

    /// Whether primitives inserted now go into an effect layer.
    pub(crate) fn in_effect(&self) -> bool {
        !self.open_effects.is_empty()
    }

    /// The scene primitives inserted now go into.
    pub(super) fn innermost(&mut self) -> &mut Scene {
        match self.open_effects.len() {
            0 => self,
            len => &mut self.open_effects[len - 1].scene,
        }
    }
}

/// Sets the part of the layer's subtree that is drawn into its texture and
/// returns what the composited layer covers or reads, or `None` if it draws
/// nothing.
fn layer_bounds(content: &mut EffectContent) -> Option<Bounds<ScaledPixels>> {
    let effect = &content.effect;
    if effect.opacity <= 0.0 {
        return None;
    }
    let visible = effect.subtree_clip()?;
    let mut subtree = content.scene.content_bounds.intersect(&visible);
    if effect.clip.is_some() {
        subtree = subtree.intersect(&effect.bounds);
    }
    let largest = size(
        ScaledPixels(MAX_TEXTURE_SIDE),
        ScaledPixels(MAX_TEXTURE_SIDE),
    );
    let texture = subtree
        .dilate(effect.spread())
        .intersect(&visible)
        .intersect(&Bounds::centered_at(visible.center(), largest));
    let mut covered = Bounds::default();
    if !subtree.is_empty() && !texture.is_empty() {
        content.texture_bounds = snap_outward(texture);
        covered = content.texture_bounds;
    }
    if effect.backdrop.is_some() {
        covered = covered.join(&effect.bounds);
    }
    if covered.is_empty() {
        return None;
    }
    let mut covered = effect.transform.transform_bounds(covered);
    if let Some(backdrop) = effect.backdrop {
        covered = covered.dilate(backdrop.read_spread().max(backdrop.shadow_spread()));
    }
    let covered = covered.intersect(&effect.content_mask.bounds);
    (!covered.is_empty()).then_some(covered)
}

fn snap_outward(bounds: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
    let floor =
        |p: Point<ScaledPixels>| point(ScaledPixels(p.x.0.floor()), ScaledPixels(p.y.0.floor()));
    let ceil =
        |p: Point<ScaledPixels>| point(ScaledPixels(p.x.0.ceil()), ScaledPixels(p.y.0.ceil()));
    Bounds::from_corners(floor(bounds.origin), ceil(bounds.bottom_right()))
}
