package aether

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"strings"
)

func encodeJSON(value any) []byte {
	var buffer bytes.Buffer
	encoder := json.NewEncoder(&buffer)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(value); err != nil {
		panic(err)
	}
	return bytes.TrimSuffix(buffer.Bytes(), []byte("\n"))
}

func (p ContextPolicy) minimum() int { return p.OverheadBytes + 2*p.SummaryBytes + 513 }

func (p ContextPolicy) size(view Snapshot, tools []ToolDefinition, history History) int {
	return p.OverheadBytes + len(encodeJSON(map[string]any{
		"context": history, "tools": tools, "pending": view.Pending, "completed": view.Completed,
		"feedback": view.Feedback, "system_prompt": view.SystemPrompt, "budget": view.Budget,
	}))
}

type summaryKey struct {
	previous, fragment string
	allowance          int
}

type compaction struct {
	through  int
	retained map[int]bool
	summary  string
}

func (a *Agent) startCompaction(r *run, view Snapshot, tools []ToolDefinition, budget int) {
	if a.summarizer == nil {
		a.finish(r, Failed, "context limit reached; model needs a summarizer")
		return
	}
	r.view.Phase = "compacting"
	a.emit(r, "context.compacting", map[string]any{"through": view.Context.Through, "input_version": view.InputVersion})
	fragmentBudget := r.contextLimit
	a.effect(r, func() func() {
		update, err := a.policy.compact(view, tools, budget, fragmentBudget, func(key summaryKey) (string, error) {
			return a.summarize(r, view.InputVersion, key)
		})
		return func() {
			if r.view.State.Terminal() {
				return
			}
			r.view.ModelPending, r.view.Phase = false, ""
			if err != nil {
				var modelErr *ModelError
				if !errors.As(err, &modelErr) {
					modelErr = &ModelError{Message: err.Error(), Kind: Fatal}
				}
				if modelErr.Usage != nil {
					a.recordUsage(r, modelErr.Usage)
				}
				a.recover(r, modelErr, nil)
			} else {
				history := &r.view.Context
				history.Summary, history.Through = update.summary, update.through
				retained := make([]Message, 0, len(history.Messages))
				for _, message := range history.Messages {
					if message.ID > update.through || update.retained[message.ID] {
						retained = append(retained, message)
					}
				}
				history.Messages = retained
				a.conversations[view.ConversationID].sampleTokens = 0
				clear(r.summaryCache)
				r.dirty = true
				a.emit(r, "context.compacted", map[string]any{"through": history.Through, "retained": len(retained)})
			}
			a.drive(r)
		}
	})
}

func (a *Agent) summarize(r *run, version int, key summaryKey) (string, error) {
	a.mu.Lock()
	if r.view.State.Terminal() {
		a.mu.Unlock()
		return "", context.Canceled
	}
	if content, ok := r.summaryCache[key]; ok {
		a.emit(r, "context.summary_reused", nil)
		a.mu.Unlock()
		return content, nil
	}
	if r.view.SummaryCalls >= a.limits.SummaryCalls {
		a.mu.Unlock()
		return "", &ModelError{Message: "summary_call_limit", Kind: Fatal}
	}
	r.view.SummaryCalls++
	a.emit(r, "context.summary_started", map[string]any{"call": r.view.SummaryCalls})
	a.mu.Unlock()
	ctx, cancel := context.WithTimeout(r.ctx, a.limits.ModelTimeout)
	defer cancel()
	result, err := a.callSummarizer(ctx, key)
	if errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return "", &ModelError{Message: "summary timeout", Kind: Transient, Usage: map[string]any{}}
	}
	if err != nil {
		return "", err
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if r.view.State.Terminal() {
		return "", context.Canceled
	}
	a.recordUsage(r, result.Usage)
	if strings.TrimSpace(result.Content) == "" || len(encodeJSON(result.Content)) > key.allowance {
		return "", &ModelError{Message: "summary empty or exceeds allowance", Kind: InvalidResponse}
	}
	if version == r.view.InputVersion {
		r.summaryCache[key] = result.Content
	}
	return result.Content, nil
}

func (a *Agent) callSummarizer(ctx context.Context, key summaryKey) (summary Summary, err error) {
	defer func() {
		if recover() != nil {
			err = &ModelError{Message: "summarizer panicked", Kind: Fatal}
		}
	}()
	return a.summarizer.Summarize(ctx, key.previous, key.fragment, key.allowance)
}

func (p ContextPolicy) compact(view Snapshot, tools []ToolDefinition, budget, fragmentBudget int, summarize func(summaryKey) (string, error)) (compaction, error) {
	messages := view.Context.Messages
	if len(messages) == 0 {
		return compaction{}, errors.New("context cannot fit without messages")
	}
	for keep := min(p.KeepRecent, len(messages)-1); keep >= 0; keep-- {
		cut := len(messages) - keep
		through := max(view.Context.Through, messages[cut-1].ID)
		template := History{Summary: strings.Repeat("x", p.SummaryBytes), Through: through, Messages: []Message{}}
		if p.size(view, tools, template) > budget {
			break
		}
		allowance := min(budget/4, budget-p.size(view, tools, template))
		retained := []Message{}
		for _, message := range messages[:cut] {
			if message.Source == "user" && len(encodeJSON(append(retained, message))) <= allowance {
				retained = append(retained, message)
			}
		}
		retainedIDs := make(map[int]bool, len(retained))
		for _, message := range retained {
			retainedIDs[message.ID] = true
		}
		template.Messages = append(retained, messages[cut:]...)
		if p.size(view, tools, template) > budget {
			continue
		}
		summary := view.Context.Summary
		err := p.fragments(messages[:cut], fragmentBudget, func(fragment string) error {
			var err error
			summary, err = summarize(summaryKey{summary, fragment, p.SummaryBytes})
			return err
		})
		return compaction{through: through, retained: retainedIDs, summary: summary}, err
	}
	return compaction{}, errors.New("system prompt, tools or pending operations exceed context allowance")
}

func (p ContextPolicy) fragments(messages []Message, budget int, yield func(string) error) error {
	fits := func(fragment string) bool {
		return p.OverheadBytes+256+len(encodeJSON(map[string]string{
			"previous_summary": strings.Repeat("x", p.SummaryBytes), "next_fragment": fragment,
		})) <= budget
	}
	batch := []Message{}
	for _, message := range messages {
		if fits(string(encodeJSON(append(batch, message)))) {
			batch = append(batch, message)
			continue
		}
		if len(batch) > 0 {
			if err := yield(string(encodeJSON(batch))); err != nil {
				return err
			}
			batch = batch[:0]
		}
		if fits(string(encodeJSON([]Message{message}))) {
			batch = append(batch, message)
			continue
		}
		record := []rune(string(encodeJSON(message)))
		for offset := 0; offset < len(record); {
			piece := func(length int) string {
				return string(encodeJSON(map[string]any{
					"id": message.ID, "source": message.Source, "offset": offset,
					"fragment": string(record[offset : offset+length]),
				}))
			}
			low, high := 0, len(record)-offset
			for low < high {
				middle := (low + high + 1) / 2
				if fits(piece(middle)) {
					low = middle
				} else {
					high = middle - 1
				}
			}
			if low == 0 {
				return errors.New("summary wrapper exceeds context allowance")
			}
			if err := yield(piece(low)); err != nil {
				return err
			}
			offset += low
		}
	}
	if len(batch) > 0 {
		return yield(string(encodeJSON(batch)))
	}
	return nil
}
