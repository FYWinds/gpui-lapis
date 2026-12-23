use crate::{
    App, Bounds, ContentMask, Corners, CustomShader, Effect, EntityId, PaintEffect, PaintShader,
    Pixels, ShaderUniforms, Window, effect::record_backdrop_luminance, point, px,
};

/// What a layer's subtree is clipped to grows to a multiple of this, so that
/// cached views in a layer whose effect is animated are rarely repainted.
const LAYER_CLIP_STEP: f32 = 256.0;

impl Window {
    /// Paints what `f` paints into a layer composited with `effect`. Points in
    /// `effect` are relative to `bounds`, which the clip and the backdrop fill.
    ///
    /// The current content mask clips the composited layer. What `f` paints is
    /// only clipped to about the part that can show through it once blurred and
    /// transformed, so that blur at the mask's edge has what lies beyond.
    /// Text inside a layer is antialiased in grayscale.
    ///
    /// Elements `f` paints must be prepainted in [`Self::prepaint_effect`] with
    /// the same `bounds` and `effect`.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_effect<R>(
        &mut self,
        bounds: Bounds<Pixels>,
        effect: &Effect,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint();
        if effect.is_identity() {
            return f(self);
        }
        let mut effect = self.resolve_effect(bounds, effect, self.content_mask());
        effect.opacity *= self.element_opacity;
        if let Some(trail) = effect.backdrop.as_mut().and_then(|it| it.trail.as_mut()) {
            trail.painted_at = self.animation_time;
        }
        let mask = self.layer_content_mask(&effect);
        self.next_frame.scene.push_effect(effect);
        self.content_mask_stack.push(mask);
        let result = self.with_opaque_elements(f);
        self.content_mask_stack.pop();
        self.next_frame.scene.pop_effect();
        result
    }

    /// Prepaints what [`Self::paint_effect`] paints with the same `bounds` and
    /// `effect`, so that cached views inside know what they are painted into.
    ///
    /// This method should only be called during the prepaint phase of element drawing.
    pub fn prepaint_effect<R>(
        &mut self,
        bounds: Bounds<Pixels>,
        effect: &Effect,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_prepaint();
        if effect.is_identity() {
            return f(self);
        }
        let outer_mask = self.layer_mask;
        let effect = self.resolve_effect(
            bounds,
            effect,
            outer_mask.unwrap_or_else(|| self.content_mask()),
        );
        self.layer_mask = Some(self.layer_content_mask(&effect));
        let result = self.with_opaque_elements(f);
        self.layer_mask = outer_mask;
        result
    }

    fn resolve_effect(
        &self,
        bounds: Bounds<Pixels>,
        effect: &Effect,
        content_mask: ContentMask<Pixels>,
    ) -> PaintEffect {
        effect.to_paint(bounds, content_mask, self.scale_factor(), self.rem_size())
    }

    /// The content mask of what is painted into a layer.
    fn layer_content_mask(&self, effect: &PaintEffect) -> ContentMask<Pixels> {
        // A transform that flattens the layer leaves nothing to show.
        let clip = effect.subtree_clip().unwrap_or_default();
        let step = LAYER_CLIP_STEP * self.scale_factor();
        let min = clip.origin.map(|value| (value.0 / step).floor());
        let max = clip.bottom_right().map(|value| (value.0 / step).ceil());
        ContentMask {
            bounds: Bounds::from_corners(
                point(px(min.x * LAYER_CLIP_STEP), px(min.y * LAYER_CLIP_STEP)),
                point(px(max.x * LAYER_CLIP_STEP), px(max.y * LAYER_CLIP_STEP)),
            ),
        }
    }

    /// Calls `f` without the inherited opacity, which the layer it draws into
    /// is composited with.
    fn with_opaque_elements<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let opacity = std::mem::replace(&mut self.element_opacity, 1.0);
        let result = f(self);
        self.element_opacity = opacity;
        result
    }

    /// The view being drawn, if a frame is.
    pub(crate) fn drawn_view(&self) -> Option<EntityId> {
        self.rendered_entity_stack.last().copied()
    }

    /// Takes what the GPU has measured for backdrop probes since the last call
    /// and redraws the views that read a measurement that moved.
    pub(super) fn follow_backdrop_probes(&mut self, cx: &mut App) {
        for (probe, luminance) in self.platform_window.take_backdrop_readings() {
            for view in record_backdrop_luminance(probe, luminance) {
                cx.notify(view);
            }
        }
    }

    /// Compiles `shader` in the background. A shader that isn't ready when it is
    /// first drawn holds up that frame, so call this ahead, for example when the
    /// window opens.
    pub fn prepare_shader(&self, shader: &CustomShader, cx: &App) {
        if let Some(compile) = self.platform_window.shader_compiler() {
            let shader = shader.clone();
            cx.background_executor()
                .spawn(async move { compile(&shader) })
                .detach();
        }
    }

    /// Fills `bounds` with `shader`. With a non-zero `uniforms.time_rate` the
    /// window keeps presenting frames until a frame without it is drawn.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_shader(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        shader: &CustomShader,
        uniforms: ShaderUniforms,
        cx: &App,
    ) {
        self.invalidator.debug_assert_paint();
        let scale_factor = self.scale_factor();
        self.next_frame.scene.insert_primitive(PaintShader {
            order: 0,
            bounds: bounds.scale(scale_factor),
            content_mask: self.content_mask().scale(scale_factor),
            corner_radii: corner_radii
                .clamp_radii_for_quad_size(bounds.size)
                .scale(scale_factor),
            opacity: self.element_opacity(),
            shader: shader.clone(),
            params: uniforms.params,
            time: uniforms.time,
            time_rate: uniforms.time_rate,
            painted_at: cx.background_executor().now() - cx.synced_animation_epoch,
        });
    }
}

#[cfg(test)]
mod tests {
    use std::{rc::Rc, time::Duration};

    use crate::{
        AppContext as _, Backdrop, BackdropProbe, Context, Effect, Entity, IntoElement, LightTrail,
        ParentElement as _, Render, RequestFrameOptions, StyleRefinement, Styled as _,
        TestAppContext, Window, WindowHandle, blue, div, px, red, size, white, with_effect,
    };

    /// Counts how often it is rendered. Holds a quad far to the right.
    #[derive(Default)]
    struct Child {
        renders: usize,
    }

    impl Render for Child {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders += 1;
            div()
                .size_full()
                .relative()
                .child(div().absolute().left(px(1500.)).size(px(10.)).bg(red()))
        }
    }

    struct Root {
        effect: Effect,
        opacity: f32,
        child: Entity<Child>,
    }

    impl Render for Root {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let child = self
                .child
                .clone()
                .cached(StyleRefinement::default().size_full());
            div()
                .size_full()
                .opacity(self.opacity)
                .child(with_effect(child, self.effect))
        }
    }

    fn open(cx: &mut TestAppContext, effect: Effect) -> WindowHandle<Root> {
        cx.open_window(size(px(2000.), px(200.)), move |_, cx| Root {
            effect,
            opacity: 1.0,
            child: cx.new(|_| Child::default()),
        })
    }

    /// Draws with `effect` and returns how many quads its layer holds and how
    /// often the child has been rendered.
    fn draw(cx: &mut TestAppContext, window: WindowHandle<Root>, effect: Effect) -> (usize, usize) {
        window
            .update(cx, |root, _, cx| {
                root.effect = effect;
                cx.notify();
            })
            .unwrap();
        cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();
        window
            .update(cx, |root, window, cx| {
                let contents = window.rendered_frame.scene.effect_contents();
                let quads = contents.iter().map(|content| content.scene.quads.len());
                (quads.sum(), root.child.read(cx).renders)
            })
            .unwrap()
    }

    #[gpui::test]
    fn cached_view_repaints_what_a_smaller_layer_clipped(cx: &mut TestAppContext) {
        let zoomed = Effect::new().origin(px(0.), px(0.)).scale(2.0);
        let window = open(cx, zoomed);
        assert_eq!(draw(cx, window, zoomed).0, 0);
        assert_eq!(draw(cx, window, zoomed.scale(0.9)).0, 1);
    }

    #[gpui::test]
    fn cached_view_repaints_on_entering_and_leaving_a_layer(cx: &mut TestAppContext) {
        let window = open(cx, Effect::new());
        let plain = draw(cx, window, Effect::new()).1;
        let layered = draw(cx, window, Effect::new().opacity(0.5)).1;
        assert_eq!(layered, plain + 1);
        assert_eq!(draw(cx, window, Effect::new().opacity(0.6)).1, layered);
        assert_eq!(draw(cx, window, Effect::new()).1, layered + 1);
    }

    #[gpui::test]
    fn inherited_opacity_fades_the_whole_layer(cx: &mut TestAppContext) {
        let effect = Effect::new().opacity(0.8);
        let window = open(cx, effect);
        window.update(cx, |root, _, _| root.opacity = 0.5).unwrap();
        draw(cx, window, effect);
        window
            .update(cx, |_, window, _| {
                let [content] = window.rendered_frame.scene.effect_contents() else {
                    panic!("one layer");
                };
                assert_eq!(content.effect.opacity, 0.4);
                assert_eq!(content.scene.quads[0].background, red().into());
            })
            .unwrap();
    }

    #[gpui::test]
    fn a_trail_of_light_goes_on_without_a_redraw(cx: &mut TestAppContext) {
        let with_rate = |rate| {
            Effect::new().backdrop(Backdrop {
                trail: Some(LightTrail {
                    at: 0.25,
                    rate,
                    color: blue(),
                    tip: white(),
                    fade: px(40.),
                    groove: white().opacity(0.1),
                    opacity: 1.,
                    width: px(2.),
                    head: px(2.),
                    halo: px(2.),
                    halo_opacity: 0.2,
                    reach: size(px(60.), px(40.)),
                    glow: 0.5,
                    lift: 1.,
                    ceiling: 1.,
                    shade: 0.,
                    mark: None,
                }),
                ..Backdrop::default()
            })
        };
        let window = open(cx, with_rate(0.01));
        let after = |cx: &mut TestAppContext, rate, seconds| {
            let renders = draw(cx, window, with_rate(rate)).1;
            cx.executor().advance_clock(Duration::from_secs(seconds));
            cx.update_window(window.into(), |_, window, cx| {
                window.advance_scene_animations(cx);
                let scene = &window.rendered_frame.scene;
                let trail = scene.effect_contents()[0].effect.trail().unwrap();
                (
                    trail.along.0 / trail.length.0,
                    scene.animation_frame_interval(),
                )
            })
            .map(|(at, interval)| ((at * 1000.).round(), interval.is_some(), renders))
            .unwrap()
        };
        let (at, moves, renders) = after(cx, 0.01, 10);
        assert_eq!((at, moves), (350., true));
        assert_eq!(after(cx, 0.01, 100), (1000., false, renders));
        assert_eq!(after(cx, 0., 10), (250., false, renders));
    }

    #[gpui::test]
    fn cached_view_replays_nested_layers(cx: &mut TestAppContext) {
        struct Nested;

        impl Render for Nested {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let quad = || div().size(px(20.)).bg(red());
                let inner = with_effect(quad(), Effect::new().opacity(0.5));
                let outer = div().child(quad()).child(inner).child(quad());
                div()
                    .child(with_effect(outer, Effect::new().opacity(0.8)))
                    .child(quad())
            }
        }

        struct Outer(Entity<Nested>);

        impl Render for Outer {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.0
                    .clone()
                    .cached(StyleRefinement::default().size_full())
            }
        }

        let window = cx.add_window(|_, cx| Outer(cx.new(|_| Nested)));
        let mut frames = Vec::new();
        for _ in 0..3 {
            window.update(cx, |_, _, cx| cx.notify()).unwrap();
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                let scene = &window.rendered_frame.scene;
                let contents = scene.effect_contents().iter();
                let layers = contents.map(|content| {
                    let inner = content.scene.effects.iter().map(|layer| layer.content);
                    (
                        content.texture_bounds,
                        content.scene.quads.len(),
                        inner.collect::<Vec<_>>(),
                    )
                });
                frames.push((
                    scene.quads.len(),
                    scene.effects.len(),
                    layers.collect::<Vec<_>>(),
                ));
            })
            .unwrap();
        }
        let (quads, effects, layers) = &frames[0];
        assert_eq!((*quads, *effects), (1, 1));
        let nesting: Vec<_> = layers
            .iter()
            .map(|(_, quads, inner)| (*quads, inner.clone()))
            .collect();
        assert_eq!(nesting, [(1, vec![]), (2, vec![0])]);
        assert_eq!(frames[1], frames[0]);
        assert_eq!(frames[2], frames[0]);
    }

    #[gpui::test]
    fn moved_probe_redraws_only_the_views_that_read_it(cx: &mut TestAppContext) {
        struct Reader {
            probe: Option<Rc<BackdropProbe>>,
            seen: Vec<Option<f32>>,
        }

        impl Render for Reader {
            fn render(&mut self, window: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let probe = self.probe.as_ref();
                self.seen
                    .push(probe.and_then(|probe| probe.luminance(window)));
                div()
            }
        }

        struct Both([Entity<Reader>; 2]);

        impl Render for Both {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let cached = |view: &Entity<Reader>| {
                    view.clone()
                        .cached(StyleRefinement::default().size(px(10.)))
                };
                div().children(self.0.each_ref().map(cached))
            }
        }

        let probe = Rc::new(BackdropProbe::new());
        let id = probe.id();
        let views = [Some(probe), None].map(|probe| {
            cx.new(|_| Reader {
                probe,
                seen: Vec::new(),
            })
        });
        let window = cx.add_window({
            let views = views.clone();
            |_, _| Both(views)
        });
        let platform = cx.test_window(window.into());
        platform.simulate_active_status_change(true);
        let frame = |reading: Option<f32>| {
            if let Some(luminance) = reading {
                platform.simulate_backdrop_reading(id, luminance);
            }
            platform.simulate_frame_request(RequestFrameOptions::default());
        };
        // Draws the activated window.
        frame(None);
        for view in &views {
            view.update(cx, |view, _| view.seen.clear());
        }
        // A reading arrives with a frame request that has nothing to draw, and
        // the request after it draws. One within 0.01 of the last is ignored.
        for reading in [Some(0.4), None, Some(0.405), None, Some(0.8), None, None] {
            frame(reading);
        }
        let seen = views.map(|view| view.read_with(cx, |view, _| view.seen.clone()));
        assert_eq!(seen[0], [Some(0.4), Some(0.8)]);
        assert_eq!(seen[1], []);
    }
}
