//! What the wrapper writes to the host's output list for each queued change of a parameter
//! ([`OutputParamEvent`]): the decisions of [`Wrapper::handle_out_events()`], apart from the host
//! and the plugin so that they can be tested without either.
//!
//! [`Wrapper::handle_out_events()`]: super::wrapper::Wrapper::handle_out_events

use clap_sys::events::{CLAP_EVENT_PARAM_GESTURE_BEGIN, CLAP_EVENT_PARAM_GESTURE_END};

use super::wrapper::OutputParamEvent;

/// Write one queued event to the host.
///
/// - `open`: the parameters whose gesture has been written as begun and not yet as ended, by
///   hash, as the host has them -- a begin the host's list took opens one, an end it took closes
///   it. `None` when the caller could not take the record: everything is then written as if no
///   gesture were open, and nothing is recorded. Nothing here grows `open` past its capacity,
///   so with room reserved for every parameter this never allocates.
/// - `set_value(hash, plain value)`: sets the plugin's own parameter; called once, before
///   anything is written, for the two events that carry a value.
/// - `push_gesture(hash, type)` and `push_value(hash, plain value)`: write a gesture begin or end
///   (`type` is `CLAP_EVENT_PARAM_GESTURE_BEGIN` or `CLAP_EVENT_PARAM_GESTURE_END`) or a value to
///   the host's list, and say whether the list took it.
///
/// An [`OutputParamEvent::GestureValue`] is written as a begin, the value and an end, in that
/// order -- or as the value alone while a gesture on its parameter is open, so that no gesture
/// is begun twice or ended by an end that is not its own. A gesture whose begin the list took is
/// ended whatever became of its value; one whose begin the list refused is not ended (its value
/// is still written, bare).
///
/// Returns whether the host's list took everything that was written.
pub(super) fn write(
    change: OutputParamEvent,
    open: Option<&mut Vec<u32>>,
    mut set_value: impl FnMut(u32, f64),
    mut push_gesture: impl FnMut(u32, u16) -> bool,
    mut push_value: impl FnMut(u32, f64) -> bool,
) -> bool {
    match change {
        OutputParamEvent::BeginGesture { param_hash } => {
            let begun = push_gesture(param_hash, CLAP_EVENT_PARAM_GESTURE_BEGIN);
            if begun
                && let Some(open) = open
                && !open.contains(&param_hash)
                && open.len() < open.capacity()
            {
                open.push(param_hash);
            }
            begun
        }
        OutputParamEvent::SetValue {
            param_hash,
            clap_plain_value,
        } => {
            set_value(param_hash, clap_plain_value);
            push_value(param_hash, clap_plain_value)
        }
        OutputParamEvent::EndGesture { param_hash } => {
            let ended = push_gesture(param_hash, CLAP_EVENT_PARAM_GESTURE_END);
            if ended && let Some(open) = open {
                open.retain(|open_hash| *open_hash != param_hash);
            }
            ended
        }
        OutputParamEvent::GestureValue {
            param_hash,
            clap_plain_value,
        } => {
            set_value(param_hash, clap_plain_value);
            if open.is_some_and(|open| open.contains(&param_hash)) {
                return push_value(param_hash, clap_plain_value);
            }
            let begun = push_gesture(param_hash, CLAP_EVENT_PARAM_GESTURE_BEGIN);
            let valued = push_value(param_hash, clap_plain_value);
            let ended = !begun || push_gesture(param_hash, CLAP_EVENT_PARAM_GESTURE_END);
            begun && valued && ended
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};

    use super::*;

    const X: u32 = 11;
    const Y: u32 = 22;
    const BEGIN: u16 = CLAP_EVENT_PARAM_GESTURE_BEGIN;
    const END: u16 = CLAP_EVENT_PARAM_GESTURE_END;

    /// What reached the host's list, or the plugin's parameter, in order.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Wrote {
        Set(u32, f64),
        Gesture(u32, u16),
        Value(u32, f64),
    }

    /// A host's list that refuses the pushes whose number (from 0, counted over gestures and
    /// values together) is in `refuse`, with the record of open gestures (room for `room`).
    struct Host {
        open: Vec<u32>,
        wrote: RefCell<Vec<Wrote>>,
        pushes: Cell<usize>,
        refuse: Vec<usize>,
    }

    impl Host {
        fn new(room: usize) -> Host {
            Host {
                open: Vec::with_capacity(room),
                wrote: RefCell::new(Vec::new()),
                pushes: Cell::new(0),
                refuse: Vec::new(),
            }
        }

        fn refusing(mut self, pushes: &[usize]) -> Host {
            self.refuse = pushes.to_vec();
            self
        }

        fn write_with(&mut self, change: OutputParamEvent, with_record: bool) -> bool {
            let Host {
                open,
                wrote,
                pushes,
                refuse,
            } = self;
            let (wrote, pushes, refuse) = (&*wrote, &*pushes, &*refuse);
            // whether the host's list takes the next push
            let took = || {
                let n = pushes.get();
                pushes.set(n + 1);
                !refuse.contains(&n)
            };
            write(
                change,
                with_record.then_some(open),
                |hash, value| wrote.borrow_mut().push(Wrote::Set(hash, value)),
                |hash, type_| {
                    let took = took();
                    if took {
                        wrote.borrow_mut().push(Wrote::Gesture(hash, type_));
                    }
                    took
                },
                |hash, value| {
                    let took = took();
                    if took {
                        wrote.borrow_mut().push(Wrote::Value(hash, value));
                    }
                    took
                },
            )
        }

        fn write(&mut self, change: OutputParamEvent) -> bool {
            self.write_with(change, true)
        }

        fn take(&mut self) -> Vec<Wrote> {
            std::mem::take(self.wrote.get_mut())
        }
    }

    fn begin(param_hash: u32) -> OutputParamEvent {
        OutputParamEvent::BeginGesture { param_hash }
    }

    fn end(param_hash: u32) -> OutputParamEvent {
        OutputParamEvent::EndGesture { param_hash }
    }

    fn set(param_hash: u32, clap_plain_value: f64) -> OutputParamEvent {
        OutputParamEvent::SetValue {
            param_hash,
            clap_plain_value,
        }
    }

    fn gesture_value(param_hash: u32, clap_plain_value: f64) -> OutputParamEvent {
        OutputParamEvent::GestureValue {
            param_hash,
            clap_plain_value,
        }
    }

    /// The three events a complete gesture is.
    fn triple(hash: u32, value: f64) -> Vec<Wrote> {
        vec![
            Wrote::Set(hash, value),
            Wrote::Gesture(hash, BEGIN),
            Wrote::Value(hash, value),
            Wrote::Gesture(hash, END),
        ]
    }

    #[test]
    fn a_gesture_value_is_a_begin_the_value_and_an_end_in_that_order() {
        let mut host = Host::new(4);
        assert!(host.write(gesture_value(X, 0.0)));
        assert_eq!(host.take(), triple(X, 0.0));
        assert!(host.open.is_empty(), "a complete gesture leaves none open");
        // and again: each is a gesture of its own
        assert!(host.write(gesture_value(X, 1.0)));
        assert_eq!(host.take(), triple(X, 1.0));
    }

    #[test]
    fn the_events_that_were_there_before_are_written_as_before() {
        let mut host = Host::new(4);
        assert!(host.write(begin(X)));
        assert!(host.write(set(X, 0.5)));
        assert!(host.write(end(X)));
        assert_eq!(
            host.take(),
            vec![
                Wrote::Gesture(X, BEGIN),
                Wrote::Set(X, 0.5),
                Wrote::Value(X, 0.5),
                Wrote::Gesture(X, END)
            ]
        );
        // a bare value begins and ends nothing
        assert!(host.write(set(Y, 1.0)));
        assert_eq!(host.take(), vec![Wrote::Set(Y, 1.0), Wrote::Value(Y, 1.0)]);
        assert!(host.open.is_empty());
    }

    #[test]
    fn inside_an_open_gesture_on_its_parameter_a_gesture_value_is_the_value_alone() {
        let mut host = Host::new(4);
        assert!(host.write(begin(X)));
        assert_eq!(host.open, vec![X]);
        host.take();
        assert!(host.write(gesture_value(X, 0.0)));
        assert_eq!(
            host.take(),
            vec![Wrote::Set(X, 0.0), Wrote::Value(X, 0.0)],
            "no second begin, and no end that is not its own"
        );
        assert_eq!(host.open, vec![X], "the open gesture is still open");
        assert!(host.write(end(X)));
        assert!(host.open.is_empty());
        host.take();
        // once it is ended, a gesture value is a whole gesture again
        assert!(host.write(gesture_value(X, 0.0)));
        assert_eq!(host.take(), triple(X, 0.0));
    }

    #[test]
    fn another_parameters_open_gesture_changes_nothing() {
        let mut host = Host::new(4);
        assert!(host.write(begin(X)));
        host.take();
        assert!(host.write(gesture_value(Y, 0.0)));
        assert_eq!(host.take(), triple(Y, 0.0));
        assert_eq!(host.open, vec![X]);
    }

    #[test]
    fn a_begin_the_host_refused_opens_nothing_and_an_end_it_refused_closes_nothing() {
        let mut host = Host::new(4).refusing(&[0]);
        assert!(!host.write(begin(X)));
        assert!(host.open.is_empty(), "the host has no gesture open");
        assert!(host.write(gesture_value(X, 0.0)));
        assert_eq!(host.take(), triple(X, 0.0));

        let mut host = Host::new(4).refusing(&[1]);
        assert!(host.write(begin(X)));
        assert!(!host.write(end(X)));
        assert_eq!(host.open, vec![X], "the host still has it open");
        host.take();
        assert!(host.write(gesture_value(X, 0.0)));
        assert_eq!(host.take(), vec![Wrote::Set(X, 0.0), Wrote::Value(X, 0.0)]);
    }

    #[test]
    fn a_gesture_value_whose_begin_is_refused_is_a_bare_value_and_no_end() {
        let mut host = Host::new(4).refusing(&[0]);
        assert!(!host.write(gesture_value(X, 0.0)));
        assert_eq!(host.take(), vec![Wrote::Set(X, 0.0), Wrote::Value(X, 0.0)]);
    }

    #[test]
    fn a_gesture_value_whose_value_is_refused_is_still_ended() {
        let mut host = Host::new(4).refusing(&[1]);
        assert!(!host.write(gesture_value(X, 0.0)));
        assert_eq!(
            host.take(),
            vec![
                Wrote::Set(X, 0.0),
                Wrote::Gesture(X, BEGIN),
                Wrote::Gesture(X, END)
            ],
            "the plugin's parameter is set either way, and the gesture is ended"
        );
    }

    #[test]
    fn a_gesture_value_whose_end_is_refused_says_so() {
        let mut host = Host::new(4).refusing(&[2]);
        assert!(!host.write(gesture_value(X, 0.0)));
        assert_eq!(
            host.take(),
            vec![
                Wrote::Set(X, 0.0),
                Wrote::Gesture(X, BEGIN),
                Wrote::Value(X, 0.0)
            ]
        );
    }

    #[test]
    fn the_record_never_grows_past_its_room_and_holds_a_parameter_once() {
        let mut host = Host::new(1);
        let room = host.open.capacity();
        assert!(host.write(begin(X)));
        assert!(host.write(begin(X)));
        assert_eq!(host.open, vec![X], "once");
        for hash in 100..(100 + 4 * room as u32) {
            assert!(host.write(begin(hash)));
        }
        assert!(host.open.len() <= room);
        assert_eq!(host.open.capacity(), room, "no allocation");
    }

    #[test]
    fn without_the_record_everything_is_written_as_if_no_gesture_were_open() {
        let mut host = Host::new(4);
        assert!(host.write_with(begin(X), false));
        assert!(host.open.is_empty(), "nothing is recorded");
        assert!(host.write_with(gesture_value(X, 0.0), false));
        assert!(host.write_with(end(X), false));
        let mut want = vec![Wrote::Gesture(X, BEGIN)];
        want.extend(triple(X, 0.0));
        want.push(Wrote::Gesture(X, END));
        assert_eq!(host.take(), want);
    }
}
