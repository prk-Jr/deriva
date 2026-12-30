//! Learning-rate schedules.

use deriva_nn::NnError;
use deriva_train::{LrSchedule, Schedule};

fn factors(schedule: &LrSchedule, steps: usize) -> Vec<f64> {
    (0..steps).map(|t| schedule.factor(t)).collect()
}

#[test]
fn constant_is_always_one() {
    assert_eq!(factors(&LrSchedule::constant(), 4), [1.0; 4]);
}

#[test]
fn step_halves_after_every_block() {
    let s = LrSchedule::new(
        0,
        Schedule::Step {
            every: 2,
            gamma: 0.5,
        },
    )
    .unwrap();
    assert_eq!(factors(&s, 7), [1.0, 1.0, 0.5, 0.5, 0.25, 0.25, 0.125]);
    assert_eq!(s.factor(usize::MAX), 0.0, "underflows to 0, no panic");
}

#[test]
fn cosine_falls_from_one_to_the_floor_and_stays() {
    let s = LrSchedule::new(
        0,
        Schedule::Cosine {
            total: 4,
            floor: 0.0,
        },
    )
    .unwrap();
    let f = factors(&s, 6);
    assert_eq!(f[0], 1.0);
    assert!((f[1] - 0.853_553_390_593_273_8).abs() < 1e-15);
    assert!((f[2] - 0.5).abs() < 1e-15);
    assert_eq!(f[4..], [0.0, 0.0]);
    let floored = LrSchedule::new(
        0,
        Schedule::Cosine {
            total: 2,
            floor: 0.25,
        },
    )
    .unwrap();
    assert_eq!(factors(&floored, 4)[2..], [0.25, 0.25]);
}

#[test]
fn warmup_rises_linearly_from_one_over_w_then_starts_the_schedule_at_zero() {
    let s = LrSchedule::new(
        4,
        Schedule::Step {
            every: 2,
            gamma: 0.5,
        },
    )
    .unwrap();
    assert_eq!(factors(&s, 8), [0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 0.5, 0.5]);
    assert_eq!(s.warmup(), 4);
}

#[test]
fn invalid_settings_are_rejected() {
    let bad = [
        (
            Schedule::Step {
                every: 0,
                gamma: 0.5,
            },
            NnError::Zero {
                what: "steps per block",
            },
        ),
        (
            Schedule::Cosine {
                total: 0,
                floor: 0.0,
            },
            NnError::Zero {
                what: "cosine steps",
            },
        ),
    ];
    for (schedule, error) in bad {
        assert_eq!(LrSchedule::new(0, schedule), Err(error));
    }
    for gamma in [0.0, 1.5, f64::NAN] {
        let result = LrSchedule::new(0, Schedule::Step { every: 1, gamma });
        assert!(matches!(
            result,
            Err(NnError::InvalidSetting { name: "gamma", .. })
        ));
    }
    for floor in [-0.1, 1.1, f64::NAN] {
        let result = LrSchedule::new(0, Schedule::Cosine { total: 1, floor });
        assert!(matches!(
            result,
            Err(NnError::InvalidSetting { name: "floor", .. })
        ));
    }
}
