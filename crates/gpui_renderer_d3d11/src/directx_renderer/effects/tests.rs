use std::{cell::RefCell, rc::Rc, sync::Arc, time::Instant};

use anyhow::Result;
use gpui::{
    AnyElement, Backdrop, BackdropProbe, BgraImage, Bounds, Context, Corners, CustomShader,
    DevicePixels, Effect, GlassShape, GlassShapes, HeadlessAppContext, IntoElement,
    ParentElement as _, PlatformAtlas, PlatformHeadlessRenderer, Render, Scene, ShaderUniforms,
    Size, Styled as _, Window, WindowHandle, blue, canvas, div, hsla, point, px, red, size,
    with_effect,
};

use super::{POOL_IDLE_LIFETIME, PROBE_READBACKS};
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
