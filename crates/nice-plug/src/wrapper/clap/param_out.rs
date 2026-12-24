//! What the wrapper writes to the host's output list for each queued change of a parameter
//! ([`OutputParamEvent`]): the decisions of [`Wrapper::handle_out_events()`], apart from the host
//! and the plugin so that they can be tested without either.
//!
//! [`Wrapper::handle_out_events()`]: super::wrapper::Wrapper::handle_out_events

use atomic_refcell::AtomicRefCell;
use clap_sys::events::{CLAP_EVENT_PARAM_GESTURE_BEGIN, CLAP_EVENT_PARAM_GESTURE_END};
use crossbeam::queue::ArrayQueue;

use super::wrapper::OutputParamEvent;

/// Write every queued event to the host, in the queue's order ([`write()`] for each), and say
/// whether the host's list took everything that was written. The queue is emptied either way.
///
/// `open` is the wrapper's record of the gestures written as begun and not yet as ended. Only a
/// drain takes it, and CLAP runs `process()` and `flush()` one at a time; should a host run two
/// at once, the second finds the record taken and writes as if no gesture were open -- it does
/// not wait and does not panic.
pub(super) fn drain(
    queue: &ArrayQueue<OutputParamEvent>,
    open: &AtomicRefCell<Vec<u32>>,
    mut set_value: impl FnMut(u32, f64),
    mut push_gesture: impl FnMut(u32, u16) -> bool,
    mut push_value: impl FnMut(u32, f64) -> bool,
) -> bool {
    let mut open = open.try_borrow_mut().ok();
    let mut all_taken = true;
    while let Some(change) = queue.pop() {
        all_taken &= write(
            change,
            open.as_deref_mut(),
            &mut set_value,
            &mut push_gesture,
            &mut push_value,
        );
    }
    all_taken
}

/// Write one queued event to the host.
///
/// - `open`: the parameters whose gesture has been written as begun and not yet as ended, by
///   hash, as the host has them -- a begin the host's list took opens one (whichever event
///   wrote it), an end it took closes it. `None` when the caller could not take the record:
///   everything is then written as if no gesture were open, and nothing is recorded. Nothing
///   here grows `open` past its capacity, so with room reserved for every parameter this never
///   allocates.
/// - `set_value(hash, plain value)`: sets the plugin's own parameter; called once, before
///   anything is written, for the two events that carry a value.
/// - `push_gesture(hash, type)` and `push_value(hash, plain value)`: write a gesture begin or end
///   (`type` is `CLAP_EVENT_PARAM_GESTURE_BEGIN` or `CLAP_EVENT_PARAM_GESTURE_END`) or a value to
///   the host's list, and say whether the list took it.
///
/// An [`OutputParamEvent::GestureValue`] is written as a begin, the value and an end, in that
/// order -- or as the value alone while a gesture on its parameter is open, so that it never
/// begins a gesture the host already has as begun and never ends one with an end that is not
/// its own. When the list took its begin, its end is written whatever became of its value; when
/// the list refused its begin, no end is written (the value still is, bare). Should the list
/// take its begin and refuse its end, the host is left with the gesture begun: it is recorded
/// as open, like any other, so the parameter's next such events are values alone -- the end is
/// not written again -- until an end for that parameter is taken.
///
/// Returns whether the host's list took everything that was written.
fn write(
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
            if open
                .as_deref()
                .is_some_and(|open| open.contains(&param_hash))
            {
                return push_value(param_hash, clap_plain_value);
            }
            let begun = push_gesture(param_hash, CLAP_EVENT_PARAM_GESTURE_BEGIN);
            let valued = push_value(param_hash, clap_plain_value);
            let ended = !begun || push_gesture(param_hash, CLAP_EVENT_PARAM_GESTURE_END);
            // the list took the begin and refused the end: the host has this gesture open (the
            // record does not hold it yet, or the value would have gone alone above)
            if !ended
                && let Some(open) = open
                && open.len() < open.capacity()
            {
                open.push(param_hash);
            }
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
    fn a_gesture_value_whose_end_is_refused_says_so_and_its_gesture_is_open_from_then_on() {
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
        // the host took the begin and no end: it has X's gesture open, so the next change of X
        // is the value alone -- no second begin -- however often it comes
        for value in [1.0, 0.0] {
            assert!(host.write(gesture_value(X, value)));
            assert_eq!(
                host.take(),
                vec![Wrote::Set(X, value), Wrote::Value(X, value)],
                "inside the gesture the refused end left open"
            );
        }
        // another parameter is not touched by it
        assert!(host.write(gesture_value(Y, 0.0)));
        assert_eq!(host.take(), triple(Y, 0.0));
        // an end the host takes (an editor's gesture on X ending) closes it: whole gestures again
        assert!(host.write(end(X)));
        host.take();
        assert!(host.write(gesture_value(X, 0.0)));
        assert_eq!(host.take(), triple(X, 0.0));
    }

    /// What an EDITOR's gesture does to a gesture a refused end left open (the reviews of KEEP's
    /// use of this named it in every round): the editor's begin is written as ever, so the host
    /// is given a second begin for X. Only an end the host TAKES closes the gesture in the
    /// record: after it a gesture value is whole again; when the host refuses the editor's end
    /// too, X stays recorded and a gesture value is still the value alone.
    #[test]
    fn an_editors_gesture_on_one_left_open_begins_it_again_and_only_a_taken_end_closes_it() {
        for (refuse, taken) in [(vec![2], true), (vec![2, 5], false)] {
            let mut host = Host::new(4).refusing(&refuse);
            // pushes 0, 1, 2: the end refused, X left open
            assert!(!host.write(gesture_value(X, 0.0)));
            host.take();
            assert_eq!(host.open, vec![X]);
            // pushes 3, 4, 5: the editor's begin, value and end
            assert!(host.write(begin(X)));
            assert!(host.write(set(X, 1.0)));
            assert_eq!(host.write(end(X)), taken);
            let mut wrote = vec![
                Wrote::Gesture(X, BEGIN),
                Wrote::Set(X, 1.0),
                Wrote::Value(X, 1.0),
            ];
            if taken {
                wrote.push(Wrote::Gesture(X, END));
            }
            assert_eq!(host.take(), wrote, "a second begin for X reaches the host");
            assert_eq!(host.open, if taken { vec![] } else { vec![X] }, "held once");
            assert!(host.write(gesture_value(X, 0.0)));
            assert_eq!(
                host.take(),
                if taken {
                    triple(X, 0.0)
                } else {
                    vec![Wrote::Set(X, 0.0), Wrote::Value(X, 0.0)]
                },
                "the editor's end taken: {taken}"
            );
        }
    }

    #[test]
    fn only_a_begin_the_host_took_and_an_end_it_refused_leave_a_gesture_values_gesture_open() {
        // the begin refused: nothing is begun at the host, so the next is a whole gesture
        let mut host = Host::new(4).refusing(&[0]);
        assert!(!host.write(gesture_value(X, 0.0)));
        host.take();
        assert!(host.write(gesture_value(X, 0.0)));
        assert_eq!(host.take(), triple(X, 0.0));
        // the value refused: the gesture was begun and ended, so the next is a whole gesture
        let mut host = Host::new(4).refusing(&[1]);
        assert!(!host.write(gesture_value(X, 0.0)));
        host.take();
        assert!(host.write(gesture_value(X, 0.0)));
        assert_eq!(host.take(), triple(X, 0.0));
    }

    #[test]
    fn a_gesture_left_open_by_a_refused_end_takes_one_place_in_the_record() {
        // room for two: X's end refused twice over (pushes 2 and, in its second gesture after an
        // editor's end closed the first, push 7), then Y's begun by an editor
        let mut host = Host::new(2).refusing(&[2, 7]);
        assert!(!host.write(gesture_value(X, 0.0))); // pushes 0, 1, 2
        assert!(host.write(gesture_value(X, 0.0))); // push 3: the value alone
        assert!(host.write(end(X))); // push 4
        assert!(!host.write(gesture_value(X, 0.0))); // pushes 5, 6, 7
        assert!(host.write(begin(Y))); // push 8
        host.take();
        // both are open, each once: a value alone for each
        for hash in [X, Y] {
            assert!(host.write(gesture_value(hash, 0.0)));
            assert_eq!(
                host.take(),
                vec![Wrote::Set(hash, 0.0), Wrote::Value(hash, 0.0)]
            );
        }
        assert_eq!(host.open.capacity(), 2, "no allocation");
    }

    #[test]
    fn a_gesture_left_open_by_a_refused_end_never_grows_the_record_past_its_room() {
        // room for one, taken by an editor's gesture on Y; X's end is refused (push 3)
        let mut host = Host::new(1).refusing(&[3]);
        let room = host.open.capacity();
        assert!(host.write(begin(Y)));
        assert!(!host.write(gesture_value(X, 0.0)));
        assert_eq!(host.open, vec![Y], "no room: X is not held");
        assert_eq!(host.open.capacity(), room, "no allocation");
    }

    #[test]
    fn a_gesture_left_open_by_a_refused_end_lasts_from_one_drain_to_the_next() {
        // a release whose end the host's list refuses (push 2); the next release, in a later
        // call, must not begin the gesture a second time
        let host = Drained::new(&[2]);
        host.queue(&[gesture_value(X, 0.0)]);
        assert_eq!(
            host.drain(),
            (
                false,
                vec![
                    Wrote::Set(X, 0.0),
                    Wrote::Gesture(X, BEGIN),
                    Wrote::Value(X, 0.0)
                ]
            )
        );
        assert_eq!(host.drain(), (true, vec![]), "the end is not tried again");
        host.queue(&[gesture_value(X, 0.0)]);
        assert_eq!(
            host.drain(),
            (true, vec![Wrote::Set(X, 0.0), Wrote::Value(X, 0.0)]),
            "the value alone: the host still has the first gesture open"
        );
    }

    #[test]
    fn without_the_record_a_refused_end_is_recorded_nowhere() {
        let mut host = Host::new(4).refusing(&[2]);
        assert!(!host.write_with(gesture_value(X, 0.0), false));
        assert!(host.open.is_empty());
    }

    #[test]
    fn a_parameter_begun_again_is_held_once_and_leaves_room_for_the_others() {
        let mut host = Host::new(2);
        assert!(host.write(begin(X)));
        assert!(host.write(begin(X)));
        assert_eq!(host.open, vec![X], "once, with room to spare");
        // so the room a second entry would have taken is there for another parameter's gesture
        assert!(host.write(begin(Y)));
        assert_eq!(host.open, vec![X, Y]);
        host.take();
        assert!(host.write(gesture_value(Y, 0.0)));
        assert_eq!(
            host.take(),
            vec![Wrote::Set(Y, 0.0), Wrote::Value(Y, 0.0)],
            "inside Y's open gesture"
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

    /// A host for [`drain()`]: the queue and the record as the wrapper holds them.
    struct Drained {
        queue: ArrayQueue<OutputParamEvent>,
        open: AtomicRefCell<Vec<u32>>,
        wrote: RefCell<Vec<Wrote>>,
        pushes: Cell<usize>,
        refuse: Vec<usize>,
    }

    impl Drained {
        fn new(refuse: &[usize]) -> Drained {
            Drained {
                queue: ArrayQueue::new(16),
                open: AtomicRefCell::new(Vec::with_capacity(4)),
                wrote: RefCell::new(Vec::new()),
                pushes: Cell::new(0),
                refuse: refuse.to_vec(),
            }
        }

        fn queue(&self, events: &[OutputParamEvent]) {
            for event in events {
                assert!(self.queue.push(event.clone()).is_ok());
            }
        }

        /// One drain: whether everything was taken, and what was written.
        fn drain(&self) -> (bool, Vec<Wrote>) {
            let took = || {
                let n = self.pushes.get();
                self.pushes.set(n + 1);
                !self.refuse.contains(&n)
            };
            let all_taken = drain(
                &self.queue,
                &self.open,
                |hash, value| self.wrote.borrow_mut().push(Wrote::Set(hash, value)),
                |hash, type_| {
                    let took = took();
                    if took {
                        self.wrote.borrow_mut().push(Wrote::Gesture(hash, type_));
                    }
                    took
                },
                |hash, value| {
                    let took = took();
                    if took {
                        self.wrote.borrow_mut().push(Wrote::Value(hash, value));
                    }
                    took
                },
            );
            assert!(self.queue.is_empty(), "a drain empties the queue");
            (all_taken, std::mem::take(&mut *self.wrote.borrow_mut()))
        }
    }

    #[test]
    fn a_drain_writes_the_queue_in_its_order() {
        let host = Drained::new(&[]);
        host.queue(&[gesture_value(X, 0.0), set(Y, 1.0), gesture_value(Y, 0.0)]);
        let mut want = triple(X, 0.0);
        want.extend([Wrote::Set(Y, 1.0), Wrote::Value(Y, 1.0)]);
        want.extend(triple(Y, 0.0));
        assert_eq!(host.drain(), (true, want));
        assert_eq!(host.drain(), (true, vec![]), "an empty queue: nothing");
    }

    #[test]
    fn the_record_of_open_gestures_lasts_from_one_drain_to_the_next() {
        // an editor begins a gesture; a later call's drain finds the plugin's own change of the
        // same parameter; the editor ends its gesture in a third
        let host = Drained::new(&[]);
        host.queue(&[begin(X)]);
        assert_eq!(host.drain(), (true, vec![Wrote::Gesture(X, BEGIN)]));
        host.queue(&[gesture_value(X, 0.0)]);
        assert_eq!(
            host.drain(),
            (true, vec![Wrote::Set(X, 0.0), Wrote::Value(X, 0.0)]),
            "the value alone, inside the editor's gesture"
        );
        host.queue(&[set(X, 1.0), end(X)]);
        assert_eq!(
            host.drain(),
            (
                true,
                vec![
                    Wrote::Set(X, 1.0),
                    Wrote::Value(X, 1.0),
                    Wrote::Gesture(X, END)
                ]
            )
        );
        host.queue(&[gesture_value(X, 0.0)]);
        assert_eq!(
            host.drain(),
            (true, triple(X, 0.0)),
            "a whole gesture again"
        );
        assert!(host.open.borrow().is_empty());
        assert_eq!(host.open.borrow().capacity(), 4, "the room it was given");
    }

    #[test]
    fn a_drain_that_cannot_take_the_record_writes_as_if_no_gesture_were_open() {
        let host = Drained::new(&[]);
        host.queue(&[begin(X)]);
        host.drain();
        host.queue(&[gesture_value(X, 0.0)]);
        // another drain holds the record (a host running two at once, against CLAP's contract).
        // What is written then is this fallback's choice, pinned so that it stays a choice: no
        // wait and no panic on the audio thread, at the price of a begin for a gesture the
        // record, could it be read, would show as open
        let held = host.open.borrow_mut();
        let (all_taken, wrote) = host.drain();
        drop(held);
        assert!(all_taken);
        assert_eq!(wrote, triple(X, 0.0), "no wait, no panic: a whole gesture");
        assert_eq!(*host.open.borrow(), vec![X], "and the record is as it was");
    }

    #[test]
    fn a_drain_says_when_the_hosts_list_refused_something_and_still_empties_the_queue() {
        // the second push is refused: the first gesture's value
        let host = Drained::new(&[1]);
        host.queue(&[gesture_value(X, 0.0), gesture_value(Y, 0.0)]);
        let (all_taken, wrote) = host.drain();
        assert!(!all_taken);
        let mut want = vec![
            Wrote::Set(X, 0.0),
            Wrote::Gesture(X, BEGIN),
            Wrote::Gesture(X, END),
        ];
        want.extend(triple(Y, 0.0));
        assert_eq!(
            wrote, want,
            "the events after the refusal are still written"
        );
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
