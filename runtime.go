package aether

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"time"
	"unicode/utf8"
)

func (a *Agent) append(r *run, message Message) {
	r.sequence++
	message.ID = r.sequence
	message.RunID = r.view.RunID
	r.view.Context.Messages = append(r.view.Context.Messages, message)
}

func (a *Agent) admit(r *run, message Message) {
	r.view.InputVersion++
	message.Seq = r.view.InputVersion
	a.emit(r, "input.accepted", message)
	r.view.Inputs = append(r.view.Inputs, message)
	m := message
	m.InputSeq, m.Seq = m.Seq, 0
	a.append(r, m)
	r.view.ConsumedVersion = message.Seq
	if message.Steer {
		clear(r.waiting)
	}
	if message.OperationID != "" {
		delete(r.waiting, message.OperationID)
		for i, op := range r.view.Pending {
			if op.ID != message.OperationID {
				continue
			}
			r.view.Pending = append(r.view.Pending[:i], r.view.Pending[i+1:]...)
			op.ContextMessageID, op.Status = r.sequence, "completed"
			if data, ok := message.Content.(map[string]any); ok {
				if _, failed := data["error"]; failed {
					op.Status = "error"
				}
			}
			r.view.Completed = append(r.view.Completed, op)
			break
		}
	}
	clear(r.summaryCache)
	r.dirty = true
	a.emit(r, "input.consumed", map[string]any{"seq": message.Seq, "source": message.Source})
}

func (a *Agent) definitions() []ToolDefinition {
	defs := make([]ToolDefinition, 0, len(a.toolOrder))
	for _, name := range a.toolOrder {
		tool := a.tools[name].ToolDefinition
		tool.Parameters = copyMap(tool.Parameters)
		defs = append(defs, tool)
	}
	return defs
}

func (a *Agent) drive(r *run) {
	if r.view.State.Terminal() || r.view.ModelPending || len(r.waiting) > 0 || !r.dirty {
		return
	}
	if r.view.ModelCalls >= a.limits.ModelCalls {
		a.finish(r, Failed, "model_call_limit")
		return
	}
	r.dirty = false
	r.view.State, r.view.ModelPending = Waiting, true
	view := a.snapshot(r)
	view.Budget = a.budgets(r, 1)
	defs := a.definitions()
	size := a.policy.size(view, defs, view.Context)
	budget := r.contextLimit
	c := a.conversations[view.ConversationID]
	if a.policy.InputTokens > 0 && c.sampleTokens > 0 && reflect.DeepEqual(c.sampleTools, defs) {
		budget = min(budget, max(a.policy.minimum(), a.policy.InputTokens*c.sampleBytes/c.sampleTokens))
	}
	if size > budget {
		a.startCompaction(r, view, defs, budget)
		return
	}
	r.view.ModelCalls++
	view.ModelCalls = r.view.ModelCalls
	r.view.Phase = "deciding"
	op, started := id(), time.Now()
	a.emit(r, "model.started", map[string]any{"operation_id": op, "input_version": view.InputVersion})
	a.effect(r, func() func() {
		ctx, cancel := context.WithTimeout(r.ctx, a.limits.ModelTimeout)
		defer cancel()
		modelTools := cloneDefinitions(defs)
		decision, err := a.decide(ctx, view, modelTools)
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			err = &ModelError{Message: "model timeout", Kind: Transient, Usage: map[string]any{}}
		}
		return func() {
			if r.view.State.Terminal() {
				a.emit(r, "model.late", map[string]any{"operation_id": op})
				return
			}
			r.view.ModelPending, r.view.Phase = false, ""
			a.modelResult(r, decision, err, view.InputVersion, op, time.Since(started), size, defs)
			a.drive(r)
		}
	})
}

// Call while holding the state lock. Effects run outside it; applying their
// result and marking them settled is one ordered transition.
func (a *Agent) effect(r *run, work func() func()) {
	a.effects.Add(1)
	r.activeEffects++
	go func() {
		defer a.effects.Done()
		apply := work()
		a.mu.Lock()
		defer a.mu.Unlock()
		r.activeEffects--
		if apply != nil {
			apply()
		}
	}()
}

func cloneDefinitions(tools []ToolDefinition) []ToolDefinition {
	result := make([]ToolDefinition, len(tools))
	for index, tool := range tools {
		tool.Parameters = copyMap(tool.Parameters)
		result[index] = tool
	}
	return result
}

func (a *Agent) decide(ctx context.Context, view Snapshot, defs []ToolDefinition) (decision Decision, err error) {
	defer func() {
		if recover() != nil {
			err = errors.New("model panicked")
		}
	}()
	return a.model.Decide(ctx, view, defs)
}

func (a *Agent) modelResult(r *run, d Decision, err error, version int, op string, elapsed time.Duration, size int, defs []ToolDefinition) {
	stale := version != r.view.InputVersion
	event := map[string]any{"operation_id": op, "input_version": version, "elapsed_s": elapsed.Seconds()}
	if err != nil {
		var modelErr *ModelError
		if !errors.As(err, &modelErr) {
			event["category"], event["discarded"] = "unexpected", false
			a.emit(r, "model.failed", event)
			a.finish(r, Failed, "model: "+err.Error())
			return
		}
		event["category"], event["usage"] = string(modelErr.Kind), modelErr.Usage
		discard := stale && (modelErr.Kind == InvalidResponse || modelErr.Kind == Length)
		event["discarded"] = discard
		a.emit(r, "model.failed", event)
		if modelErr.Usage != nil {
			a.recordUsage(r, modelErr.Usage)
		}
		if discard {
			a.discard(r, version)
			return
		}
		a.recover(r, modelErr, nil)
		return
	}
	if d.FinishReason == "" {
		d.FinishReason = "stop"
	}
	a.recordUsage(r, d.Usage)
	event["finish_reason"], event["usage"], event["discarded"] = d.FinishReason, d.Usage, stale
	a.emit(r, "model.completed", event)
	if stale {
		a.discard(r, version)
		return
	}
	if d.FinishReason == "length" {
		a.recover(r, &ModelError{Message: "model_finish:length", Kind: Length}, nil)
		return
	}
	if d.FinishReason != "stop" && d.FinishReason != "tool_calls" {
		a.finish(r, Failed, "model_finish:"+d.FinishReason)
		return
	}
	if d.Wait && (len(d.Calls) > 0 || len(d.WaitFor) > 0) {
		a.invalid(r, "decision_cannot_wait_and_call")
		return
	}
	ops := make([]Operation, len(d.Calls))
	for i, call := range d.Calls {
		if strings.TrimSpace(call.Name) == "" {
			a.invalid(r, "tool name is empty")
			return
		}
		jsonArgs, err := normalize(call.Arguments)
		if err != nil {
			a.invalid(r, "invalid tool arguments")
			return
		}
		call.Arguments, _ = jsonArgs.(map[string]any)
		ops[i] = Operation{ID: id(), Call: call}
	}
	waits, err := resolveWait(d.WaitFor, ops, r.view.Pending)
	if err != nil {
		a.invalid(r, err.Error())
		return
	}
	if r.view.ToolCalls+len(ops) > a.limits.ToolCalls {
		remaining := a.limits.ToolCalls - r.view.ToolCalls
		if remaining == 0 || r.view.ModelCalls >= a.limits.ModelCalls || r.view.Recoveries >= a.limits.ModelRetries {
			a.finish(r, Failed, "tool_call_limit")
		} else {
			a.recover(r, &ModelError{Message: "tool_call_limit", Kind: InvalidResponse}, map[string]any{
				"code": "tool_call_limit", "requested": len(ops), "remaining": remaining,
				"message": "No tool calls ran. Request fewer tools, or return a complete answer.",
			})
		}
		return
	}
	if tokens, ok := counter(d.Usage["prompt_tokens"]); a.policy.InputTokens > 0 && ok && tokens > 0 {
		c := a.conversations[r.view.ConversationID]
		c.sampleBytes, c.sampleTokens, c.sampleTools = size, tokens, defs
	}
	r.view.Feedback = nil
	if d.Content != "" {
		r.view.Output = d.Content
		a.append(r, Message{Source: "assistant", Content: d.Content})
		a.emit(r, "output", map[string]any{"content": d.Content})
	}
	for _, key := range waits {
		r.waiting[key] = true
	}
	for _, tool := range ops {
		a.startTool(r, tool)
	}
	switch {
	case len(ops) > 0 || d.Wait || len(r.waiting) > 0:
		r.dirty = false
		if d.Wait || len(r.waiting) > 0 {
			view := a.snapshot(r)
			a.emit(r, "run.waiting", map[string]any{"pending": view.Pending, "waiting_for": view.WaitingFor})
		}
	case d.Content != "":
		if len(r.view.Pending) == 0 {
			a.finish(r, Succeeded, "")
		} else {
			r.dirty = false
		}
	default:
		a.invalid(r, "empty_decision")
	}
}

func resolveWait(refs []any, newOps, pending []Operation) ([]string, error) {
	result := []string{}
	if refs == nil {
		for _, op := range newOps {
			result = append(result, op.ID)
		}
		return result, nil
	}
	for _, ref := range refs {
		if key, ok := ref.(string); ok {
			for _, op := range pending {
				if op.ID == key {
					result = append(result, key)
					break
				}
			}
		} else if position, ok := counter(ref); ok && position < len(newOps) {
			result = append(result, newOps[position].ID)
		}
	}
	if len(result) != len(refs) {
		return nil, errors.New("invalid_wait_for")
	}
	return result, nil
}

func (a *Agent) startTool(r *run, op Operation) {
	r.view.ToolCalls++
	r.view.Pending = append(r.view.Pending, op)
	a.emit(r, "tool.started", op)
	tool := a.tools[op.Name]
	ctx, cancel := context.WithTimeout(r.ctx, a.limits.ToolTimeout)
	result := make(chan any, 1)
	// Account for the handler until it exits, even if the run has already
	// received a timeout result. A late handler never publishes a second result.
	a.effect(r, func() func() {
		out := a.callTool(ctx, tool, op)
		return func() { result <- out }
	})
	a.effect(r, func() func() {
		defer cancel()
		var out any
		select {
		case out = <-result:
		case <-ctx.Done():
			out = map[string]any{"error": ctx.Err().Error()}
		}
		return func() {
			if r.view.State.Terminal() {
				a.emit(r, "tool.late", map[string]any{"operation_id": op.ID, "name": op.Name})
				return
			}
			a.admit(r, Message{Source: "tool", Content: out, OperationID: op.ID, Name: op.Name, Arguments: op.Arguments})
			a.drive(r)
		}
	})
}

func (a *Agent) callTool(ctx context.Context, tool Tool, op Operation) (out any) {
	defer func() {
		if failure := recover(); failure != nil {
			out = map[string]any{"error": fmt.Sprintf("tool panic: %v", failure)}
		}
	}()
	if tool.Handler == nil {
		return map[string]any{"error": "unknown tool: " + op.Name}
	}
	args := copyMap(op.Arguments)
	if args == nil {
		args = map[string]any{}
	}
	value, err := tool.Handler(ctx, args)
	if ctx.Err() != nil {
		err = ctx.Err()
	}
	if err != nil {
		return map[string]any{"error": err.Error()}
	}
	raw, err := json.Marshal(value)
	if err != nil {
		return map[string]any{"error": "tool result must be JSON"}
	}
	if utf8.RuneCount(raw) > a.limits.ToolResultChars {
		return map[string]any{"error": "tool result exceeds character limit; narrow the request"}
	}
	out, _ = normalize(json.RawMessage(raw))
	return out
}

func (a *Agent) invalid(r *run, message string) {
	a.recover(r, &ModelError{Message: message, Kind: InvalidResponse}, nil)
}

func (a *Agent) discard(r *run, version int) {
	r.view.DiscardedDecisions++
	r.dirty = true
	a.emit(r, "decision.discarded", map[string]any{"input_version": version, "current_version": r.view.InputVersion})
}

func (a *Agent) recover(r *run, problem *ModelError, feedback any) {
	switch problem.Kind {
	case Transient, ContextLimit, InvalidResponse, Length:
	default:
		a.finish(r, Failed, problem.Error())
		return
	}
	if r.view.Recoveries >= a.limits.ModelRetries {
		a.finish(r, Failed, "recovery_exhausted:"+problem.Error())
		return
	}
	r.view.Recoveries++
	if problem.Kind == ContextLimit {
		clear(r.summaryCache)
		budget := max(a.policy.minimum(), r.contextLimit*65/100)
		if budget >= r.contextLimit {
			a.finish(r, Failed, "context allowance cannot be reduced further")
			return
		}
		r.contextLimit = budget
	}
	if problem.Kind == InvalidResponse || problem.Kind == Length {
		if feedback == nil {
			feedback = "Return a complete executable response with valid arguments or a complete text answer."
		}
		r.view.Feedback = feedback
	}
	delay := min(a.limits.RetryDelay, 30*time.Second)
	for i := 1; i < r.view.Recoveries && delay > 0 && delay < 30*time.Second; i++ {
		delay = min(delay*2, 30*time.Second)
	}
	delay = min(30*time.Second, max(delay, problem.RetryAfter))
	r.view.Phase, r.view.State, r.view.ModelPending = "retrying", Waiting, true
	a.emit(r, "model.retrying", map[string]any{"category": string(problem.Kind), "reason": problem.Error(), "attempt": r.view.Recoveries, "delay": delay.Seconds()})
	a.effect(r, func() func() {
		timer := time.NewTimer(delay)
		defer timer.Stop()
		select {
		case <-r.ctx.Done():
			return nil
		case <-timer.C:
		}
		return func() {
			if r.view.State.Terminal() {
				return
			}
			r.view.ModelPending, r.view.Phase, r.dirty = false, "", true
			a.drive(r)
		}
	})
}

func (a *Agent) finish(r *run, state State, message string) {
	if r.view.State.Terminal() {
		return
	}
	r.view.State, r.view.Error, r.finishedAt = state, message, time.Now()
	if state != Succeeded {
		a.append(r, Message{Source: "runtime", Content: map[string]any{
			"state": string(state), "error": message, "unfinished_operations": copyOperations(r.view.Pending),
		}})
	}
	c := a.conversations[r.view.ConversationID]
	if c.active == r.view.RunID {
		c.active, c.history, c.sequence = "", copyHistory(r.view.Context), r.sequence
	}
	r.view.ModelPending, r.view.Phase, r.dirty = false, "", false
	r.view.Pending = []Operation{}
	clear(r.waiting)
	clear(r.summaryCache)
	a.emit(r, "run."+string(state), map[string]any{"output": r.view.Output, "error": message})
	for sub := range r.subs {
		sub.close()
	}
	r.cancel()
	close(r.done)
}

func counter(value any) (int, bool) {
	switch n := value.(type) {
	case int:
		return n, n >= 0
	case int64:
		return int(n), n >= 0 && int64(int(n)) == n
	case json.Number:
		i, err := n.Int64()
		return int(i), err == nil && i >= 0 && int64(int(i)) == i
	default:
		return 0, false
	}
}

func (a *Agent) recordUsage(r *run, usage map[string]any) {
	r.view.UsageReports.Calls++
	for _, key := range []string{"prompt_tokens", "completion_tokens"} {
		if _, ok := counter(usage[key]); !ok {
			r.view.Usage["known"] = false
		}
	}
	accumulate(r.view.Usage, usage, r.view.UsageReports.Fields, "")
}

func accumulate(target, usage map[string]any, fields map[string]int, prefix string) {
	for key, value := range usage {
		if key == "known" {
			continue
		}
		switch v := value.(type) {
		case map[string]any:
			child, ok := target[key].(map[string]any)
			if !ok && target[key] == nil {
				child = map[string]any{}
				target[key] = child
				ok = true
			}
			if ok {
				accumulate(child, v, fields, prefix+key+".")
			}
		default:
			current, ok := counter(target[key])
			if n, valid := counter(v); valid && (ok || target[key] == nil) {
				target[key] = current + n
				fields[prefix+key]++
			}
		}
	}
}
