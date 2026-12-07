package aether_test

import (
	"context"
	"errors"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ruifengc/aether-go"
)

type modelFunc func(context.Context, aether.Snapshot, []aether.ToolDefinition) (aether.Decision, error)

func (f modelFunc) Decide(ctx context.Context, view aether.Snapshot, tools []aether.ToolDefinition) (aether.Decision, error) {
	return f(ctx, view, tools)
}

type summarizeFunc func(context.Context, string, string, int) (aether.Summary, error)

func (f summarizeFunc) Summarize(ctx context.Context, previous, fragment string, budget int) (aether.Summary, error) {
	return f(ctx, previous, fragment, budget)
}

func agent(t *testing.T, model aether.Model, options aether.Options) *aether.Agent {
	t.Helper()
	a, err := aether.New(model, options)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := a.Close(); err != nil {
			t.Error(err)
		}
	})
	return a
}

func submit(t *testing.T, a *aether.Agent, input aether.Input) aether.Receipt {
	t.Helper()
	r, err := a.Submit(input)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func wait(t *testing.T, a *aether.Agent, id string) aether.Snapshot {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel()
	s, err := a.Wait(ctx, id)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func receive[T any](t *testing.T, c <-chan T) T {
	t.Helper()
	select {
	case value := <-c:
		return value
	case <-time.After(4 * time.Second):
		t.Fatal("timed out waiting for runtime")
	}
	var zero T
	return zero
}

func TestNewInputDiscardsInFlightOutputAndTools(t *testing.T) {
	started := make(chan struct{}, 1)
	release := make(chan struct{})
	var executions atomic.Int32
	m := modelFunc(func(ctx context.Context, v aether.Snapshot, _ []aether.ToolDefinition) (aether.Decision, error) {
		if v.InputVersion == 1 {
			started <- struct{}{}
			select {
			case <-release:
			case <-ctx.Done():
				return aether.Decision{}, ctx.Err()
			}
			return aether.Decision{Content: "old", Calls: []aether.Call{{Name: "effect"}}}, nil
		}
		return aether.Decision{Content: "new"}, nil
	})
	a := agent(t, m, aether.Options{Tools: []aether.Tool{{
		ToolDefinition: aether.ToolDefinition{Name: "effect"},
		Handler:        func(context.Context, map[string]any) (any, error) { executions.Add(1); return nil, nil },
	}}})
	first := submit(t, a, aether.Input{Content: "first", MessageID: "original"})
	receive(t, started)
	second := submit(t, a, aether.Input{Content: "correction", RunID: first.RunID, MessageID: "correction", Steer: true})
	repeat := submit(t, a, aether.Input{Content: "correction", RunID: first.RunID, MessageID: "correction", Steer: true})
	if repeat.InputVersion != second.InputVersion || !repeat.Duplicate {
		t.Fatalf("duplicate = %+v", repeat)
	}
	if _, err := a.Submit(aether.Input{Content: "different", MessageID: "correction"}); err == nil {
		t.Fatal("conflicting ID accepted")
	}
	close(release)
	view := wait(t, a, first.RunID)
	if view.State != aether.Succeeded || view.Output != "new" || view.DiscardedDecisions != 1 || executions.Load() != 0 {
		t.Fatalf("unexpected run: %+v", view)
	}
	journal, err := a.Query(first.RunID, 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, event := range journal.Events {
		if event.Type == "tool.started" {
			t.Fatal("stale decision started a tool")
		}
		if data, ok := event.Data.(map[string]any); ok && event.Type == "output" && data["content"] != "new" {
			t.Fatal("stale output observed")
		}
	}
}

func TestWaitForSelectedToolAndFinishAfterOtherResult(t *testing.T) {
	releaseSlow := make(chan struct{})
	published := make(chan struct{}, 1)
	m := modelFunc(func(_ context.Context, v aether.Snapshot, _ []aether.ToolDefinition) (aether.Decision, error) {
		switch len(v.Completed) {
		case 0:
			return aether.Decision{Calls: []aether.Call{{Name: "slow"}, {Name: "fast"}}, WaitFor: []any{1}}, nil
		case 1:
			if v.Completed[0].Name != "fast" || len(v.Pending) != 1 {
				return aether.Decision{}, errors.New("expected fast result only")
			}
			published <- struct{}{}
			return aether.Decision{Content: "partial"}, nil
		default:
			return aether.Decision{Content: "finished"}, nil
		}
	})
	slow := aether.Tool{ToolDefinition: aether.ToolDefinition{Name: "slow"}, Handler: func(ctx context.Context, _ map[string]any) (any, error) {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-releaseSlow:
			return "slow", nil
		}
	}}
	fast := aether.Tool{ToolDefinition: aether.ToolDefinition{Name: "fast"}, Handler: func(context.Context, map[string]any) (any, error) { return "fast", nil }}
	a := agent(t, m, aether.Options{Tools: []aether.Tool{slow, fast}})
	run := submit(t, a, aether.Input{Content: "start"})
	receive(t, published)
	close(releaseSlow)
	finished := wait(t, a, run.RunID)
	if finished.State != aether.Succeeded || finished.Output != "finished" || finished.ToolCalls != 2 {
		t.Fatalf("unexpected run: %+v", finished)
	}
}

func TestPromptConversationSideQuestionAndEvents(t *testing.T) {
	m := modelFunc(func(_ context.Context, v aether.Snapshot, _ []aether.ToolDefinition) (aether.Decision, error) {
		if v.SystemPrompt != "app\n\nextra" {
			return aether.Decision{}, errors.New("missing prompt")
		}
		if v.SideQuestion {
			return aether.Decision{Content: "side answer"}, nil
		}
		return aether.Decision{Content: v.Context.Messages[len(v.Context.Messages)-1].Content.(string)}, nil
	})
	a := agent(t, m, aether.Options{SystemPrompt: "app"})
	if err := a.RegisterPrompt("extra"); err != nil {
		t.Fatal(err)
	}
	first := submit(t, a, aether.Input{ConversationID: "project", Content: "first"})
	stored := wait(t, a, first.RunID)
	if err := a.RegisterPrompt("too late"); err == nil {
		t.Fatal("prompt changed after submission")
	}
	ask, err := a.Ask(context.Background(), first.RunID, "side?")
	if err != nil || ask.Content != "side answer" {
		t.Fatalf("side question = %+v, %v", ask, err)
	}
	second := submit(t, a, aether.Input{ConversationID: "project", Content: "second"})
	view := wait(t, a, second.RunID)
	if len(view.Context.Messages) != 4 || len(stored.Context.Messages) != 2 || view.Output != "second" {
		t.Fatalf("continuation = %+v", view)
	}
	replay, err := a.Subscribe(second.RunID, 20, 0)
	if err != nil {
		t.Fatal(err)
	}
	count := 0
	for event := range replay.Events() {
		count++
		if event.Seq != count {
			t.Fatalf("event order: %+v", event)
		}
	}
	if count != view.Cursor || replay.Err() != nil {
		t.Fatalf("replay count %d / %d, %v", count, view.Cursor, replay.Err())
	}
	small, err := a.Subscribe(second.RunID, 1, 0)
	if err != nil || !errors.Is(small.Err(), aether.ErrSubscriptionOverflow) {
		t.Fatalf("overflow: %v, %v", err, small.Err())
	}
	removed, err := a.Prune(1, "project")
	if err != nil || len(removed) != 1 || removed[0] != first.RunID {
		t.Fatalf("prune: %v, %v", removed, err)
	}
	if err := a.Forget("project"); err != nil {
		t.Fatal(err)
	}
	if _, err := a.Query(second.RunID); !errors.Is(err, aether.ErrNotFound) {
		t.Fatalf("forgotten run: %v", err)
	}
}

func TestCompactionPreservesNewInputAndRetries(t *testing.T) {
	started := make(chan struct{}, 1)
	release := make(chan struct{})
	var summaries, decisions atomic.Int32
	policy := aether.ContextPolicy{InputBytes: 3100, SummaryBytes: 100, KeepRecent: 1, OverheadBytes: 256}
	model := modelFunc(func(_ context.Context, v aether.Snapshot, _ []aether.ToolDefinition) (aether.Decision, error) {
		if decisions.Add(1) == 1 {
			return aether.Decision{}, &aether.ModelError{Kind: aether.Transient, Message: "try again"}
		}
		if v.Context.Summary != "folded" {
			return aether.Decision{}, errors.New("missing summary")
		}
		if v.Context.Messages[len(v.Context.Messages)-1].Content != "new correction" {
			return aether.Decision{}, errors.New("correction was lost")
		}
		return aether.Decision{Content: "done"}, nil
	})
	summary := summarizeFunc(func(ctx context.Context, _, _ string, _ int) (aether.Summary, error) {
		if summaries.Add(1) == 1 {
			started <- struct{}{}
			select {
			case <-release:
			case <-ctx.Done():
				return aether.Summary{}, ctx.Err()
			}
		}
		return aether.Summary{Content: "folded"}, nil
	})
	a := agent(t, model, aether.Options{Context: &policy, Summarizer: summary})
	run := submit(t, a, aether.Input{Content: strings.Repeat("旧", 2000)})
	receive(t, started)
	submit(t, a, aether.Input{RunID: run.RunID, Content: "new correction"})
	close(release)
	view := wait(t, a, run.RunID)
	if view.State != aether.Succeeded || view.SummaryCalls < 2 || view.Recoveries != 1 || view.ModelCalls != 2 {
		t.Fatalf("compaction = %+v", view)
	}
}

type closingModel struct {
	started, finished chan struct{}
	closed            atomic.Bool
}

func (m *closingModel) Decide(ctx context.Context, _ aether.Snapshot, _ []aether.ToolDefinition) (aether.Decision, error) {
	close(m.started)
	<-ctx.Done()
	close(m.finished)
	return aether.Decision{}, ctx.Err()
}
func (m *closingModel) Close() error {
	select {
	case <-m.finished:
		m.closed.Store(true)
		return nil
	default:
		return errors.New("closed before inference finished")
	}
}

func TestCancellationAndCloseJoinModel(t *testing.T) {
	model := &closingModel{started: make(chan struct{}), finished: make(chan struct{})}
	a := agent(t, model, aether.Options{})
	run := submit(t, a, aether.Input{Content: "run"})
	receive(t, model.started)
	if err := a.Cancel(run.RunID); err != nil {
		t.Fatal(err)
	}
	if got := wait(t, a, run.RunID); got.State != aether.Cancelled {
		t.Fatalf("state = %s", got.State)
	}
	if err := a.Close(); err != nil || !model.closed.Load() {
		t.Fatalf("close: %v", err)
	}
	if _, err := a.Submit(aether.Input{Content: "closed"}); !errors.Is(err, aether.ErrClosed) {
		t.Fatalf("submit after close: %v", err)
	}
}

func TestToolDeadlineReleasesWaitBeforeHandlerSettles(t *testing.T) {
	started := make(chan struct{}, 1)
	release := make(chan struct{})
	limits := aether.DefaultLimits()
	limits.ToolTimeout = 30 * time.Millisecond
	m := modelFunc(func(_ context.Context, snapshot aether.Snapshot, _ []aether.ToolDefinition) (aether.Decision, error) {
		if len(snapshot.Completed) == 0 {
			return aether.Decision{Calls: []aether.Call{{Name: "slow"}}}, nil
		}
		if snapshot.Completed[0].Status != "error" {
			return aether.Decision{}, errors.New("expected deadline to become a tool error")
		}
		return aether.Decision{Content: "handled timeout"}, nil
	})
	a := agent(t, m, aether.Options{Limits: &limits, Tools: []aether.Tool{{
		ToolDefinition: aether.ToolDefinition{Name: "slow"},
		Handler: func(context.Context, map[string]any) (any, error) {
			started <- struct{}{}
			<-release
			return "late", nil
		},
	}}})
	defer close(release)
	r := submit(t, a, aether.Input{Content: "start"})
	receive(t, started)
	view := wait(t, a, r.RunID)
	if view.State != aether.Succeeded || view.Output != "handled timeout" {
		t.Fatalf("timeout result: %+v", view)
	}
	if err := a.Forget(r.ConversationID); err == nil {
		t.Fatal("forgot a run whose tool handler is still active")
	}
}
