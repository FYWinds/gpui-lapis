use std::{cell::RefCell, rc::Rc, sync::Arc, time::Instant};

use anyhow::Result;
use gpui::{
    AnyElement, Backdrop, BackdropProbe, BgraImage, Bounds, Context, Corners, CustomShader,
    DevicePixels, Effect, GlassShape, GlassShapes, HeadlessAppContext, IntoElement, LightTrail,
    Mirror, ParentElement as _, PlatformAtlas, PlatformHeadlessRenderer, Refraction, Render,
    ScaledPixels, Scene, ShaderUniforms, Size, Styled as _, Surroundings, Window, WindowHandle,
    black, blue, canvas, div, hsla, point, px, red, size, white, with_effect,
};

use super::{
    BackdropRead, LayerReach, POOL_IDLE_LIFETIME, PROBE_READBACKS, SharedRead, share_backdrops,
};
use crate::D3D11HeadlessRenderer;

/// Lets a test reach the renderer that draws its window.
#[derive(Clone)]
struct SharedRenderer(Rc<RefCell<D3D11HeadlessRenderer>>);

impl PlatformHeadlessRenderer for SharedRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<BgraImage> {
        self.0.borrow_mut().render_scene_to_image(scene, size)
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<()> {
        self.0.borrow_mut().render_scene(scene, size)
    }

    fn sprite_atlas(&self) -> Arc<dyn PlatformAtlas> {
        self.0.borrow().sprite_atlas()
    }
}

type Build = Box<dyn Fn() -> AnyElement>;

struct Root(Build);

impl Render for Root {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        (self.0)()
    }
}

struct Stage {
    renderer: SharedRenderer,
    cx: HeadlessAppContext,
    window: WindowHandle<Root>,
}

impl Stage {
    /// A window of 100 by 100 logical pixels.
    fn new() -> Self {
        let renderer = SharedRenderer(Rc::new(RefCell::new(
            D3D11HeadlessRenderer::new().expect("a D3D11 device"),
        )));
        let shared = renderer.clone();
        let mut cx = HeadlessAppContext::with_platform(
            Arc::new(gpui::NoopTextSystem::new()),
            Arc::new(()),
            move || Ok(Some(Box::new(shared.clone()))),
        );
        let window = cx
            .open_window(size(px(100.), px(100.)), |_, cx| {
                gpui::AppContext::new(cx, |_| Root(Box::new(|| div().into_any_element())))
            })
            .expect("a window");
        Self {
            renderer,
            cx,
            window,
        }
    }

    fn draw(&mut self, build: impl Fn() -> AnyElement + 'static) -> BgraImage {
        self.cx
            .update_window(self.window.into(), |root, window, cx| {
                root.downcast::<Root>()
                    .expect("the root view")
                    .update(cx, |root, _| root.0 = Box::new(build));
                window.draw(cx).clear(cx);
            })
            .expect("the window draws");
        self.cx
            .capture_screenshot(self.window.into())
            .expect("a screenshot")
    }
}

/// The color at `x`, `y` in logical pixels, as RGB.
fn pixel(image: &BgraImage, x: f32, y: f32) -> [u8; 3] {
    let scale = image.size().width.0 as f32 / 100.0;
    let index = ((y * scale) as usize * image.size().width.0 as usize + (x * scale) as usize) * 4;
    let [b, g, r, _] = image.as_bytes()[index..index + 4] else {
        panic!("{x}, {y} is outside the image");
    };
    [r, g, b]
}

const RED: [u8; 3] = [255, 0, 0];
const BLUE: [u8; 3] = [0, 0, 255];

#[test]
fn backdrop_sliding_out_of_the_window_blurs_any_strip_left() {
    let mut stage = Stage::new();
    for sigma in [3.0, 14.0, 60.0] {
        // The read region ends at the bounds plus three deviations; from there
        // on, a strip of a few pixels is all that is inside the window.
        for step in 0..40 {
            let top = 100.0 + sigma * 3.0 - step as f32 * 0.5;
            stage.draw(move || {
                let glass = with_effect(
                    div().absolute().left_0().top(px(top)).size(px(50.)),
                    Effect::new().backdrop(Backdrop {
                        blur: px(sigma),
                        ..Backdrop::default()
                    }),
                );
                div().size_full().bg(red()).child(glass).into_any_element()
            });
        }
    }
}

/// Draws `capsule` over red and checks that it is a blue capsule.
fn assert_capsule(capsule: impl Fn() -> AnyElement + 'static) {
    let image = Stage::new().draw(move || {
        let bounds = div()
            .absolute()
            .left(px(10.))
            .top(px(30.))
            .w(px(80.))
            .h(px(40.));
        div()
            .size_full()
            .bg(red())
            .child(bounds.child(capsule()))
            .into_any_element()
    });
    assert_eq!(pixel(&image, 50., 50.), BLUE, "center");
    assert_eq!(pixel(&image, 13., 50.), BLUE, "end");
    assert_eq!(pixel(&image, 12., 32.), RED, "corner");
}

#[test]
fn oversized_clip_radii_make_a_capsule() {
    assert_capsule(|| {
        let effect = Effect::new().clip(Corners::all(px(9999.)));
        with_effect(div().size_full().bg(blue()), effect).into_any_element()
    });
}

#[test]
fn oversized_backdrop_radii_make_a_capsule() {
    assert_capsule(|| {
        let effect = Effect::new().backdrop(Backdrop {
            tint: blue(),
            corner_radii: Corners::all(px(9999.)),
            ..Backdrop::default()
        });
        with_effect(div().size_full(), effect).into_any_element()
    });
}

#[test]
fn oversized_glass_shape_radius_makes_a_capsule() {
    assert_capsule(|| {
        let shape = GlassShape {
            bounds: Bounds::new(point(px(0.), px(0.)), size(px(80.), px(40.))),
            corner_radius: px(9999.),
        };
        let effect = Effect::new().backdrop(Backdrop {
            tint: blue(),
            shapes: Some(GlassShapes::new(px(0.), &[shape])),
            ..Backdrop::default()
        });
        with_effect(div().size_full(), effect).into_any_element()
    });
}

#[test]
fn oversized_shader_radii_make_a_capsule() {
    assert_capsule(|| {
        let shader = CustomShader::new(
            "float4 shade(ShaderInput input) { return float4(0.0, 0.0, 1.0, 1.0); }",
        );
        canvas(
            |_, _, _| {},
            move |bounds, _, window, cx| {
                let radii = Corners::all(px(9999.));
                window.paint_shader(bounds, radii, &shader, ShaderUniforms::default(), cx);
            },
        )
        .size_full()
        .into_any_element()
    });
}

#[test]
fn glass_fades_with_the_opacity_it_inherits() {
    let mut stage = Stage::new();
    for (opacity, expected) in [(0.0, RED), (0.5, [128, 0, 128]), (1.0, BLUE)] {
        let image = stage.draw(move || {
            let glass = Effect::new().backdrop(Backdrop {
                tint: blue(),
                ..Backdrop::default()
            });
            let group = div()
                .size_full()
                .opacity(opacity)
                .child(with_effect(div().size_full(), glass));
            div().size_full().bg(red()).child(group).into_any_element()
        });
        let color = pixel(&image, 50., 50.);
        let close = |(a, b): (&u8, u8)| a.abs_diff(b) <= 1;
        assert!(
            color.iter().zip(expected).all(close),
            "{opacity}: {color:?}"
        );
    }
}

#[test]
fn textures_stay_until_frames_stop_using_them() {
    let mut stage = Stage::new();
    // A wide blur goes through textures it is done with before the frame ends.
    stage.draw(|| {
        let blurred = Effect::new().blur(px(20.));
        with_effect(div().size_full().bg(blue()), blurred).into_any_element()
    });
    let later = Instant::now() + POOL_IDLE_LIFETIME * 2;
    // Every texture of the frame on screen stays, however long nothing is drawn.
    assert!(
        !stage
            .renderer
            .0
            .borrow_mut()
            .renderer()
            .effects
            .pool
            .trim(later)
    );

    stage.draw(|| div().into_any_element());
    let mut renderer = stage.renderer.0.borrow_mut();
    let pool = &mut renderer.renderer().effects.pool;
    assert!(!pool.trim(Instant::now()));
    assert!(!pool.textures.is_empty());
    assert!(pool.trim(later));
    assert!(pool.textures.is_empty());
}

#[test]
fn growing_layer_replaces_its_textures() {
    let mut stage = Stage::new();
    let mut draw = |width: f32, height: f32| {
        stage.draw(move || {
            let layer = div().w(px(width)).h(px(height)).bg(blue());
            with_effect(layer, Effect::new().blur(px(2.))).into_any_element()
        });
        let mut renderer = stage.renderer.0.borrow_mut();
        renderer.renderer().effects.pool.textures.len()
    };
    let at_first = draw(20., 20.);
    for step in 1..=20 {
        let size = 20. + 12. * step as f32;
        assert!(draw(size, size) <= at_first, "{size}");
    }
}

#[test]
fn last_frame_is_measured_when_no_frame_follows() {
    let probe = BackdropProbe::new();
    let id = probe.id();
    let mut stage = Stage::new();
    // More frames than there are readbacks, none of them read meanwhile.
    let levels = [0.1, 0.3, 0.5, 0.7, 0.9];
    for level in levels {
        stage.draw(move || {
            let glass = Effect::new().backdrop(Backdrop {
                probe: Some(id),
                ..Backdrop::default()
            });
            div()
                .size_full()
                .bg(hsla(0., 0., level, 1.))
                .child(with_effect(div().size_full(), glass))
                .into_any_element()
        });
    }
    // Taking the screenshot waited for the GPU.
    let mut renderer = stage.renderer.0.borrow_mut();
    let readings = renderer.renderer().take_backdrop_readings();
    assert_eq!(readings.len(), PROBE_READBACKS);
    let (last, luminance) = readings[PROBE_READBACKS - 1];
    assert_eq!(last, id);
    assert!((luminance - 0.9).abs() < 0.01, "{luminance}");
    assert!(renderer.renderer().take_backdrop_readings().is_empty());
}

/// A pane of `backdrop` over the whole window, on a black left and a white
/// right half.
fn over_an_edge(backdrop: Backdrop) -> AnyElement {
    let right = div().absolute().left(px(50.)).top_0().size_full();
    div()
        .size_full()
        .bg(black())
        .child(right.bg(white()))
        .child(with_effect(
            div().absolute().inset_0(),
            Effect::new().backdrop(backdrop),
        ))
        .into_any_element()
}

#[test]
fn backdrop_blur_has_the_deviation_asked_for() {
    let mut stage = Stage::new();
    // On and between the levels it is mixed from.
    for sigma in [0.4, 0.6, 0.8, 1.0, 1.4, 2.0, 3.0, 4.5, 6.0, 9.0] {
        let image = stage.draw(move || {
            over_an_edge(Backdrop {
                blur: px(sigma),
                ..Backdrop::default()
            })
        });
        // The slope of a blurred edge is the blur's density.
        let level = |x: usize| f32::from(pixel(&image, x as f32 / 2.0, 50.)[1]) / 255.0;
        let steps: Vec<f32> = (1..200).map(|x| level(x) - level(x - 1)).collect();
        assert!(steps.iter().all(|step| *step >= -0.005), "{sigma} rings");
        let variance: f32 = steps
            .iter()
            .enumerate()
            .map(|(x, step)| step * (x as f32 + 1.0 - 100.0).powi(2))
            .sum();
        let measured = variance.max(0.0).sqrt() / 2.0;
        assert!(
            (measured - sigma).abs() < 0.1 + sigma * 0.08,
            "{sigma} came out as {measured}"
        );
    }
}

#[test]
fn backdrop_stays_still_under_moving_glass() {
    let mut stage = Stage::new();
    let mut before: Option<BgraImage> = None;
    for step in 0..8 {
        let image = stage.draw(move || {
            let bars = (0..10).map(|bar| {
                let bar = div().absolute().left(px(bar as f32 * 10. + 1.));
                bar.top_0().h_full().w(px(3.)).bg(white())
            });
            let glass = Effect::new().backdrop(Backdrop {
                blur: px(5.),
                ..Backdrop::default()
            });
            let moving = div()
                .absolute()
                .left(px(step as f32 * 0.5))
                .top(px(step as f32 * 1.5))
                .size(px(80.));
            div()
                .size_full()
                .bg(black())
                .children(bars)
                .child(with_effect(moving, glass))
                .into_any_element()
        });
        if let Some(before) = &before {
            for x in 20..70 {
                let (now, then) = (
                    pixel(&image, x as f32, 45.)[0],
                    pixel(before, x as f32, 45.)[0],
                );
                assert!(now.abs_diff(then) <= 1, "{x} in step {step}: {then}, {now}");
            }
        }
        before = Some(image);
    }
}

#[test]
fn glass_edge_shows_what_is_further_inside() {
    let image = Stage::new().draw(|| {
        let glass = Effect::new().backdrop(Backdrop {
            refraction: Some(Refraction {
                depth: px(10.),
                distance: px(20.),
            }),
            ..Backdrop::default()
        });
        let below = div().absolute().left_0().top(px(70.)).size_full();
        let pane = div()
            .absolute()
            .left(px(10.))
            .top(px(20.))
            .w(px(80.))
            .h(px(60.));
        div()
            .size_full()
            .bg(red())
            .child(below.bg(blue()))
            .child(with_effect(pane, glass))
            .into_any_element()
    });
    // The blue band ends 10 inside the edge. The bevel brings what is above it
    // to the edge, and leaves what is as deep as it is wide.
    assert_eq!(pixel(&image, 50., 79.), RED);
    assert_eq!(pixel(&image, 50., 71.), BLUE);
    assert_eq!(pixel(&image, 50., 85.), BLUE);
}

#[test]
fn only_a_strip_at_the_edge_mirrors_what_is_inside() {
    let image = Stage::new().draw(|| {
        let glass = Effect::new().backdrop(Backdrop {
            blur: px(0.3),
            mirror: Some(Mirror {
                width: px(6.),
                depth: px(16.),
                distance: px(32.),
            }),
            ..Backdrop::default()
        });
        let band = div().absolute().left_0().top(px(18.)).w_full().h(px(12.));
        div()
            .size_full()
            .bg(red())
            .child(band.bg(blue()))
            .child(with_effect(div().absolute().inset_0(), glass))
            .into_any_element()
    });
    assert_eq!(pixel(&image, 50., 1.), BLUE);
    for y in 7..17 {
        assert_eq!(pixel(&image, 50., y as f32), RED, "{y}");
    }
    assert_eq!(pixel(&image, 50., 25.), BLUE);
}

#[test]
fn a_trail_lights_the_glass_under_what_is_drawn_on_it() {
    let image = Stage::new().draw(|| {
        let glass = Effect::new().backdrop(Backdrop {
            trail: Some(LightTrail {
                at: 0.5,
                rate: 0.,
                color: blue(),
                tip: white(),
                fade: px(10.),
                groove: gpui::transparent_black(),
                opacity: 1.,
                width: px(2.),
                head: px(3.),
                halo: px(1.),
                halo_opacity: 0.2,
                reach: size(px(40.), px(40.)),
                glow: 0.5,
                lift: 1.,
                ceiling: 1.,
                shade: 0.,
                mark: None,
            }),
            ..Backdrop::default()
        });
        let pane = div().absolute().left_0().top(px(20.)).w_full().h(px(60.));
        let label = div().absolute().left(px(60.)).top(px(5.)).size(px(10.));
        div()
            .size_full()
            .bg(black())
            .child(with_effect(pane.child(label.bg(red())), glass))
            .into_any_element()
    });
    let blueness = |x, y| pixel(&image, x, y)[2];
    assert_eq!(pixel(&image, 50., 21.), [255; 3]);
    assert_eq!(pixel(&image, 20., 21.), BLUE);
    assert!(blueness(50., 28.) > blueness(50., 40.) && blueness(50., 40.) > 0);
    assert!(blueness(50., 28.) > 2 * blueness(20., 28.) && blueness(20., 28.) > 0);
    assert_eq!(blueness(50., 75.), 0);
    assert_eq!(pixel(&image, 65., 30.), RED);
}

#[test]
fn small_glass_bends_nothing_in_from_beyond_it() {
    let image = Stage::new().draw(|| {
        let glass = Effect::new().backdrop(Backdrop {
            corner_radii: Corners::all(px(40.)),
            refraction: Some(Refraction {
                depth: px(30.),
                distance: px(60.),
            }),
            ..Backdrop::default()
        });
        let small = div()
            .absolute()
            .left(px(20.))
            .top(px(45.))
            .w(px(60.))
            .h(px(10.));
        div()
            .size_full()
            .bg(blue())
            .child(small.bg(red()).child(with_effect(div().size_full(), glass)))
            .into_any_element()
    });
    for y in [46., 48., 50., 52., 54.] {
        assert_eq!(pixel(&image, 50., y), RED, "{y}");
    }
}

#[test]
fn light_surroundings_darken_and_a_light_spot_does_not() {
    let mut stage = Stage::new();
    let mut lightness = |width: f32| {
        let image = stage.draw(move || {
            let spot = div()
                .absolute()
                .left(px(50. - width / 2.))
                .top(px(50. - width / 2.))
                .size(px(width));
            let glass = Effect::new().backdrop(Backdrop {
                surroundings: Some(Surroundings {
                    blur: px(12.),
                    darken: 0.5,
                    lighten: 0.,
                }),
                ..Backdrop::default()
            });
            div()
                .size_full()
                .bg(black())
                .child(spot.bg(white()))
                .child(with_effect(div().absolute().inset_0(), glass))
                .into_any_element()
        });
        pixel(&image, 50., 50.)[1]
    };
    assert!(lightness(4.) > 240);
    assert!(lightness(100.).abs_diff(128) <= 2);
}

#[test]
fn glass_corners_set_in_gradually() {
    let image = Stage::new().draw(|| {
        let glass = Effect::new().backdrop(Backdrop {
            tint: blue(),
            corner_radii: Corners::all(px(20.)),
            ..Backdrop::default()
        });
        let pane = div().absolute().left_0().top_0().size(px(100.));
        div()
            .size_full()
            .bg(red())
            .child(with_effect(pane, glass))
            .into_any_element()
    });
    // A circular corner would leave the edge 20 from the corner.
    assert_ne!(pixel(&image, 22., 0.), BLUE);
    assert_eq!(pixel(&image, 32., 0.), BLUE);
    assert_eq!(pixel(&image, 7., 7.), BLUE);
    assert_eq!(pixel(&image, 5., 5.), RED);
}

/// A layer that is drawn at `bounds` and shows what is 5 around them, but
/// averages 20 around them.
fn glass(x: f32, y: f32, width: f32, height: f32) -> LayerReach {
    let scaled = |value: f32| ScaledPixels::from(value);
    let drawn = Bounds::new(
        point(scaled(x), scaled(y)),
        size(scaled(width), scaled(height)),
    );
    LayerReach {
        drawn,
        read: Some(BackdropRead {
            area: drawn.dilate(scaled(20.)),
            visible: drawn.dilate(scaled(5.)),
            last_level: 3,
        }),
    }
}

/// A layer without glass at these bounds.
fn plain(x: f32, y: f32, width: f32, height: f32) -> LayerReach {
    LayerReach {
        read: None,
        ..glass(x, y, width, height)
    }
}

#[test]
fn layers_side_by_side_share_a_backdrop() {
    let layers = [
        glass(0., 0., 60., 36.),
        plain(0., 0., 60., 36.),
        glass(70., 0., 200., 36.),
        glass(280., 0., 60., 36.),
    ];
    let (shared, assigned) = share_backdrops(&layers);
    assert_eq!(assigned, [Some(0), None, Some(0), Some(0)]);
    let scaled = |value: f32| ScaledPixels::from(value);
    let area = Bounds::new(
        point(scaled(-20.), scaled(-20.)),
        size(scaled(380.), scaled(76.)),
    );
    let expected = SharedRead {
        area,
        last_level: 3,
        last_layer: 3,
    };
    assert_eq!(shared, [expected]);
}

#[test]
fn layers_that_show_each_other_or_are_far_apart_read_for_themselves() {
    // The second lies on the first. The third shows the first at its edge, but
    // nothing of the second, which was drawn after their copy was made.
    let stacked = [
        glass(0., 0., 100., 100.),
        glass(10., 10., 80., 80.),
        glass(103., 0., 100., 100.),
    ];
    assert_eq!(
        share_backdrops(&stacked).1,
        [Some(0), Some(1), Some(1)],
        "stacked"
    );
    let covered = [
        glass(0., 0., 60., 36.),
        plain(60., 0., 60., 36.),
        glass(70., 0., 60., 36.),
    ];
    assert_eq!(
        share_backdrops(&covered).1,
        [Some(0), None, Some(1)],
        "covered"
    );
    let apart = [glass(0., 0., 200., 900.), glass(0., 950., 1600., 64.)];
    assert_eq!(share_backdrops(&apart).1, [Some(0), Some(1)], "apart");
}
