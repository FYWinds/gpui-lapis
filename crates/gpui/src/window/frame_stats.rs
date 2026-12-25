//! Timings of presented frames, see [`Window::frame_stats`].

use std::{collections::VecDeque, time::Duration};

use gpui_scheduler::Instant;

use crate::{DrawnFrame, FrameId, Window};

/// Four seconds at 60 Hz.
const MAX_FRAMES: usize = 240;

/// Timings of one presented frame.
#[derive(Clone, Copy, Debug)]
pub struct FrameStats {
    /// When the frame was handed to the compositor.
    pub presented_at: Instant,
    /// CPU time to build the scene. `None` if an earlier scene was presented
    /// again, for example to animate it.
    pub build: Option<Duration>,
    /// CPU time to encode and present the scene.
    pub submit: Duration,
    /// GPU time. Arrives a few frames later; `None` until then or if unsupported.
    pub gpu: Option<Duration>,
    /// Fraction of the window's pixels that were redrawn, from 0 to 1.
    pub redrawn: f32,
}

#[derive(Default)]
pub(super) struct FrameStatsRecorder {
    enabled: bool,
    frames: VecDeque<(Option<FrameId>, FrameStats)>,
    /// The time spent on the scene that is presented next.
    build: Option<Duration>,
}

impl FrameStatsRecorder {
    /// The current time while frames are measured.
    pub(super) fn start(&self) -> Option<Instant> {
        self.enabled.then(Instant::now)
    }

    /// Records that the scene presented next was built since `started`.
    pub(super) fn record_build(&mut self, started: Instant) {
        self.build = Some(started.elapsed());
    }

    /// Records a presentation that began at `started`, unless it presented no
    /// frame.
    pub(super) fn record_present(&mut self, started: Instant, frame: Option<DrawnFrame>) {
        let build = self.build.take();
        let Some(DrawnFrame { id, redrawn }) = frame else {
            return;
        };
        if self.frames.len() == MAX_FRAMES {
            self.frames.pop_front();
        }
        let presented_at = Instant::now();
        self.frames.push_back((
            id,
            FrameStats {
                presented_at,
                build,
                submit: presented_at - started,
                gpu: None,
                redrawn,
            },
        ));
    }

    fn record_gpu_time(&mut self, id: FrameId, time: Duration) {
        // The frame is one of the latest.
        let mut frames = self.frames.iter_mut().rev();
        if let Some((_, stats)) = frames.find(|(frame, _)| *frame == Some(id)) {
            stats.gpu = Some(time);
        }
    }
}

impl Window {
    /// Starts or stops collecting [`Self::frame_stats`]. Costs nothing while
    /// off. Stopping discards the collected frames.
    pub fn collect_frame_stats(&mut self, enabled: bool) {
        if self.frame_stats.enabled != enabled {
            self.frame_stats = FrameStatsRecorder {
                enabled,
                ..FrameStatsRecorder::default()
            };
            self.platform_window.measure_gpu_time(enabled);
        }
    }

    /// The latest frames, oldest first, at most 240. Empty unless
    /// [`Self::collect_frame_stats`] was called.
    pub fn frame_stats(&self) -> impl ExactSizeIterator<Item = FrameStats> + '_ {
        self.frame_stats.frames.iter().map(|(_, stats)| *stats)
    }

    /// Adds the GPU times that arrived since the last call.
    pub(super) fn follow_gpu_times(&mut self) {
        if self.frame_stats.enabled {
            for (id, time) in self.platform_window.take_gpu_times() {
                self.frame_stats.record_gpu_time(id, time);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::MAX_FRAMES;
    use crate::{
        Context, FrameId, IntoElement, Render, RequestFrameOptions, TestAppContext, Window, div,
    };

    struct Empty;

    impl Render for Empty {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
        }
    }

    #[gpui::test]
    fn frames_are_listed_with_late_gpu_times(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        let platform = cx.test_window(window.into());
        let present = || {
            platform.simulate_frame_request(RequestFrameOptions {
                require_presentation: true,
                ..RequestFrameOptions::default()
            })
        };
        let stats = |cx: &mut TestAppContext| {
            window
                .update(cx, |_, window, _| window.frame_stats().collect::<Vec<_>>())
                .unwrap()
        };

        present();
        assert!(stats(cx).is_empty());

        window
            .update(cx, |_, window, cx| {
                window.collect_frame_stats(true);
                cx.notify();
            })
            .unwrap();
        present();
        present();
        let frames = stats(cx);
        assert_eq!(frames.len(), 2);
        assert!(frames[0].build.is_some());
        assert!(frames[1].build.is_none());
        assert!(frames.iter().all(|frame| frame.gpu.is_none()));
        assert!(frames.iter().all(|frame| frame.redrawn == 1.0));

        let first = platform.last_frame_id();
        let time = Duration::from_micros(300);
        present();
        platform.simulate_gpu_time(first, time);
        // A frame that is no longer listed, or never was.
        platform.simulate_gpu_time(FrameId(u64::MAX), time);
        present();
        let gpu: Vec<_> = stats(cx).iter().map(|frame| frame.gpu).collect();
        assert_eq!(gpu, [None, Some(time), None, None]);

        for _ in 0..MAX_FRAMES {
            present();
        }
        let frames = stats(cx);
        assert_eq!(frames.len(), MAX_FRAMES);
        assert!(frames.is_sorted_by_key(|frame| frame.presented_at));

        window
            .update(cx, |_, window, _| window.collect_frame_stats(false))
            .unwrap();
        present();
        assert!(stats(cx).is_empty());
    }
}
