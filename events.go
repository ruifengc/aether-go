package aether

import (
	"errors"
	"time"
)

type Subscription struct {
	agent  *Agent
	run    *run
	events chan Event
	err    error
	closed bool
}

func (s *Subscription) Events() <-chan Event { return s.events }

func (s *Subscription) Err() error {
	s.agent.mu.Lock()
	defer s.agent.mu.Unlock()
	return s.err
}

func (s *Subscription) Close() {
	s.agent.mu.Lock()
	defer s.agent.mu.Unlock()
	s.close()
}

func (s *Subscription) close() {
	if s.closed {
		return
	}
	s.closed = true
	delete(s.run.subs, s)
	s.run = nil
	close(s.events)
}

func (s *Subscription) send(event Event) {
	if s.closed {
		return
	}
	select {
	case s.events <- copyEvent(event):
	default:
		s.err = ErrSubscriptionOverflow
		for len(s.events) != 0 {
			select {
			case <-s.events:
			default:
			}
		}
		s.close()
	}
}

func checkCursor(r *run, cursors []int) error {
	if len(cursors) > 1 || (len(cursors) == 1 && (cursors[0] < 0 || cursors[0] > len(r.events))) {
		return errors.New("cursor outside available event history")
	}
	return nil
}

// Subscribe atomically replays events after an optional cursor and observes
// subsequent events. Without a cursor the first event is a snapshot.
func (a *Agent) Subscribe(runID string, buffer int, after ...int) (*Subscription, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	r := a.runs[runID]
	if r == nil {
		return nil, ErrNotFound
	}
	if buffer < 1 {
		return nil, errors.New("subscription buffer must be positive")
	}
	if err := checkCursor(r, after); err != nil {
		return nil, err
	}
	sub := &Subscription{agent: a, run: r, events: make(chan Event, buffer)}
	r.subs[sub] = struct{}{}
	if len(after) == 0 {
		// The snapshot already belongs exclusively to this subscriber.
		sub.events <- Event{RunID: runID, Seq: len(r.events), Type: "snapshot", Data: a.snapshot(r), At: time.Now()}
	} else {
		for _, event := range r.events[after[0]:] {
			sub.send(event)
		}
	}
	if r.view.State.Terminal() {
		sub.close()
	}
	return sub, nil
}

func (a *Agent) emit(r *run, kind string, data any) {
	event := copyEvent(Event{RunID: r.view.RunID, Seq: len(r.events) + 1, Type: kind, Data: data, At: time.Now()})
	r.events = append(r.events, event)
	for subscriber := range r.subs {
		subscriber.send(event)
	}
}

func copyEvent(event Event) Event {
	switch data := event.Data.(type) {
	case Message:
		event.Data = copyMessages([]Message{data})[0]
	case Operation:
		event.Data = copyOperations([]Operation{data})[0]
	default:
		event.Data = copyJSON(data)
	}
	return event
}
