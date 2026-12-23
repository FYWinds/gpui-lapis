//! When to try for a new device after one was lost, and on which adapter.

use std::time::{Duration, Instant};

use crate::directx_devices::AdapterRank;

/// Before the first attempt. Devices created sooner can leave windows blank.
const FIRST_PAUSE: Duration = Duration::from_millis(350);
/// After the first failed attempt; doubled after each one that follows.
const RETRY_PAUSE: Duration = Duration::from_millis(500);
const MAX_RETRY_PAUSE: Duration = Duration::from_secs(30);

/// How long only the GPU used so far is tried. A driver that restarts is back
/// by then, and moving to another GPU would cost more than the wait.
const PREFERRED_ONLY: Duration = Duration::from_secs(3);
/// How long only GPUs are tried, before the CPU has to render.
const HARDWARE_ONLY: Duration = Duration::from_secs(7);

/// A device that is lost sooner than this after the last recovery may have
/// been lost to what the app draws.
const STABLE_AFTER: Duration = Duration::from_secs(60);
/// After this many such losses in a row the GPU is left alone for a while:
/// Windows itself stops with an error after five driver resets in a minute.
const MAX_STRIKES: u32 = 3;

/// Before the first look for a better adapter than the one fallen back to;
/// doubled each time.
const RETURN_PAUSE: Duration = Duration::from_secs(30);
const RETURN_PAUSE_AFTER_STRIKES: Duration = Duration::from_secs(5 * 60);
const MAX_RETURN_PAUSE: Duration = Duration::from_secs(30 * 60);

/// Which adapters an attempt may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AdapterScope {
    Preferred,
    Hardware,
    Software,
    Any,
    /// Only adapters that suit better than this.
    Above(AdapterRank),
}

impl AdapterScope {
    pub(crate) fn includes(self, rank: AdapterRank) -> bool {
        match self {
            Self::Preferred => rank == AdapterRank::Preferred,
            Self::Hardware => rank > AdapterRank::Software,
            Self::Software => rank == AdapterRank::Software,
            Self::Any => true,
            Self::Above(current) => rank > current,
        }
    }
}

/// The time since a device was lost.
struct Outage {
    began: Instant,
    attempts: u32,
    next_attempt: Instant,
}

/// What an outage was like when it ended.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Recovered {
    pub(crate) after: Duration,
    pub(crate) attempts: u32,
}

pub(crate) struct RecoverySchedule {
    outage: Option<Outage>,
    /// When the current device was created.
    device_since: Instant,
    /// Losses in a row that came soon after a recovery.
    strikes: u32,
    /// When to look for a better adapter, while a worse one is used.
    return_at: Option<Instant>,
    return_pause: Duration,
}

impl RecoverySchedule {
    pub(crate) fn new(now: Instant) -> Self {
        Self {
            outage: None,
            device_since: now,
            strikes: 0,
            return_at: None,
            return_pause: RETURN_PAUSE,
        }
    }

    pub(crate) fn lost(&mut self, now: Instant) {
        if now.duration_since(self.device_since) < STABLE_AFTER {
            self.strikes += 1;
        } else {
            self.strikes = 1;
            self.return_pause = RETURN_PAUSE;
        }
        if self.avoids_hardware() {
            self.return_pause = self.return_pause.max(RETURN_PAUSE_AFTER_STRIKES);
        }
        self.return_at = None;
        self.outage = Some(Outage {
            began: now,
            attempts: 0,
            next_attempt: now + FIRST_PAUSE,
        });
    }

    /// Losses in a row that came soon after a recovery, with the last one.
    pub(crate) fn strikes(&self) -> u32 {
        self.strikes
    }

    /// Whether the GPU was lost too often and the CPU renders for a while.
    pub(crate) fn avoids_hardware(&self) -> bool {
        self.strikes >= MAX_STRIKES
    }

    /// The adapters to try now, if it is time for an attempt.
    pub(crate) fn due_attempt(&self, now: Instant) -> Option<AdapterScope> {
        let outage = self.outage.as_ref()?;
        if now < outage.next_attempt {
            return None;
        }
        let elapsed = now.duration_since(outage.began);
        Some(if elapsed >= HARDWARE_ONLY {
            AdapterScope::Any
        } else if self.avoids_hardware() {
            AdapterScope::Software
        } else if elapsed >= PREFERRED_ONLY {
            AdapterScope::Hardware
        } else {
            AdapterScope::Preferred
        })
    }

    /// Notes a failed attempt. Returns how many there were and the pause
    /// before the next.
    pub(crate) fn failed(&mut self, now: Instant) -> (u32, Duration) {
        let Some(outage) = &mut self.outage else {
            return (0, Duration::ZERO);
        };
        let pause = RETRY_PAUSE
            .saturating_mul(1 << outage.attempts.min(16))
            .min(MAX_RETRY_PAUSE);
        outage.attempts += 1;
        outage.next_attempt = now + pause;
        (outage.attempts, pause)
    }

    /// Notes that there is a device again, on an adapter of `rank`.
    pub(crate) fn recovered(&mut self, now: Instant, rank: AdapterRank) -> Option<Recovered> {
        self.device_since = now;
        self.look_for_better(now, rank);
        let outage = self.outage.take()?;
        Some(Recovered {
            after: now.duration_since(outage.began),
            attempts: outage.attempts + 1,
        })
    }

    /// Schedules the next look for an adapter that suits better than `rank`.
    pub(crate) fn look_for_better(&mut self, now: Instant, rank: AdapterRank) {
        self.return_at = (rank < AdapterRank::Preferred).then(|| {
            let at = now + self.return_pause;
            self.return_pause = (self.return_pause * 2).min(MAX_RETURN_PAUSE);
            at
        });
    }

    pub(crate) fn is_return_due(&self, now: Instant) -> bool {
        self.return_at.is_some_and(|at| now >= at)
    }

    /// Notes that a device on a better adapter replaces one that still works.
    pub(crate) fn returned(&mut self, now: Instant, rank: AdapterRank) {
        self.device_since = now;
        // One more loss like those before is enough to leave the GPU alone.
        self.strikes = self.strikes.min(MAX_STRIKES - 1);
        self.look_for_better(now, rank);
    }

    /// Lets the next loss count as the first.
    #[cfg(feature = "device-loss-simulation")]
    pub(crate) fn forget(&mut self, now: Instant) {
        *self = Self::new(now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECOND: Duration = Duration::from_secs(1);

    /// Fails every attempt until `until` and returns when they were and what
    /// they were for.
    fn fail_attempts(
        schedule: &mut RecoverySchedule,
        start: Instant,
        until: Duration,
    ) -> Vec<(Duration, AdapterScope)> {
        let step = Duration::from_millis(10);
        let mut attempts = Vec::new();
        let mut now = start;
        while now < start + until {
            if let Some(scope) = schedule.due_attempt(now) {
                attempts.push((now - start, scope));
                schedule.failed(now);
            }
            now += step;
        }
        attempts
    }

    #[test]
    fn attempts_grow_rarer_and_reach_the_cpu() {
        let start = Instant::now();
        let mut schedule = RecoverySchedule::new(start);
        let lost = start + STABLE_AFTER * 2;
        schedule.lost(lost);
        let attempts = fail_attempts(&mut schedule, lost, 600 * SECOND);

        assert_eq!(attempts[0], (FIRST_PAUSE, AdapterScope::Preferred));
        let first = |wanted| attempts.iter().find(|(_, scope)| *scope == wanted);
        assert!(first(AdapterScope::Hardware).is_some_and(|(at, _)| *at < 5 * SECOND));
        assert!(first(AdapterScope::Any).is_some_and(|(at, _)| *at < 10 * SECOND));
        assert!(first(AdapterScope::Software).is_none());

        let pauses: Vec<_> = attempts
            .windows(2)
            .map(|pair| pair[1].0 - pair[0].0)
            .collect();
        assert!(pauses.is_sorted());
        assert_eq!(pauses.last(), Some(&MAX_RETRY_PAUSE));
    }

    #[test]
    fn repeated_quick_losses_move_to_the_cpu_for_a_while() {
        let mut now = Instant::now();
        let mut schedule = RecoverySchedule::new(now);
        now += STABLE_AFTER * 2;
        for expected in [
            AdapterScope::Preferred,
            AdapterScope::Preferred,
            AdapterScope::Software,
        ] {
            schedule.lost(now);
            now += FIRST_PAUSE;
            assert_eq!(schedule.due_attempt(now), Some(expected));
            let rank = match expected {
                AdapterScope::Software => AdapterRank::Software,
                _ => AdapterRank::Preferred,
            };
            assert!(schedule.recovered(now, rank).is_some());
            now += SECOND;
        }
        now -= SECOND;
        assert!(!schedule.is_return_due(now + RETURN_PAUSE_AFTER_STRIKES - SECOND));
        now += RETURN_PAUSE_AFTER_STRIKES;
        assert!(schedule.is_return_due(now));

        // Back on the GPU, the same loss again sends it away at once and for longer.
        schedule.returned(now, AdapterRank::Preferred);
        assert!(!schedule.is_return_due(now + MAX_RETURN_PAUSE));
        now += SECOND;
        schedule.lost(now);
        now += FIRST_PAUSE;
        assert_eq!(schedule.due_attempt(now), Some(AdapterScope::Software));
        schedule.recovered(now, AdapterRank::Software);
        assert!(!schedule.is_return_due(now + RETURN_PAUSE_AFTER_STRIKES));
        assert!(schedule.is_return_due(now + RETURN_PAUSE_AFTER_STRIKES * 2));
    }

    #[test]
    fn losses_far_apart_are_all_first_ones() {
        let mut now = Instant::now();
        let mut schedule = RecoverySchedule::new(now);
        for _ in 0..10 {
            now += STABLE_AFTER;
            schedule.lost(now);
            now += FIRST_PAUSE;
            assert_eq!(schedule.due_attempt(now), Some(AdapterScope::Preferred));
            schedule.recovered(now, AdapterRank::Preferred);
        }
        assert_eq!(schedule.strikes(), 1);
    }

    #[test]
    fn a_worse_adapter_is_left_when_a_better_one_works() {
        let start = Instant::now();
        let mut schedule = RecoverySchedule::new(start);
        let mut now = start + STABLE_AFTER;
        schedule.lost(now);
        now += 8 * SECOND;
        schedule.recovered(now, AdapterRank::Software);
        now += RETURN_PAUSE;
        assert!(schedule.is_return_due(now));
        // Nothing better yet.
        schedule.look_for_better(now, AdapterRank::Software);
        assert!(!schedule.is_return_due(now + RETURN_PAUSE));
        now += RETURN_PAUSE * 2;
        assert!(schedule.is_return_due(now));
        schedule.returned(now, AdapterRank::Hardware);
        assert!(schedule.is_return_due(now + MAX_RETURN_PAUSE));
        assert!(!AdapterScope::Above(AdapterRank::Hardware).includes(AdapterRank::Hardware));
        assert!(AdapterScope::Above(AdapterRank::Hardware).includes(AdapterRank::Preferred));
    }
}
