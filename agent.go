package aether

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"
	"time"
)

type Agent struct {
	// The mutex orders state transitions and admission. Model and tool calls
	// run outside the lock and return with the version they used.
	mu            sync.Mutex
	model         Model
	summarizer    Summarizer
	limits        Limits
	policy        ContextPolicy
	prompt        string
	promptFrozen  bool
	tools         map[string]Tool
	toolOrder     []string
	runs          map[string]*run
	conversations map[string]*conversation
	receipts      map[string]admission
	ctx           context.Context
	cancel        context.CancelFunc
	effects       sync.WaitGroup
	closed        bool
	closeDone     chan struct{}
	closeErr      error
}

type conversation struct {
	active                    string
	history                   History
	sequence                  int
	sampleBytes, sampleTokens int
	sampleTools               []ToolDefinition
}

type admission struct {
	input   Input
	receipt Receipt
}

type run struct {
	view          Snapshot
	events        []Event
	subs          map[*Subscription]struct{}
	done          chan struct{}
	ctx           context.Context
	cancel        context.CancelFunc
	finishedAt    time.Time
	sequence      int
	contextLimit  int
	dirty         bool
	waiting       map[string]bool
	activeEffects int
	summaryCache  map[summaryKey]string
}

func New(model Model, options Options) (*Agent, error) {
	if model == nil {
		return nil, errors.New("model is required")
	}
	limits, policy := DefaultLimits(), DefaultContextPolicy()
	if options.Limits != nil {
		limits = *options.Limits
	}
	if options.Context != nil {
		policy = *options.Context
	}
	if limits.ModelCalls < 1 || limits.ToolCalls < 1 || limits.SummaryCalls < 1 || limits.ToolResultChars < 1 ||
		limits.ModelTimeout <= 0 || limits.ToolTimeout <= 0 || limits.ModelRetries < 0 || limits.RetryDelay < 0 {
		return nil, errors.New("invalid execution limits")
	}
	if policy.SummaryBytes < 1 || policy.OverheadBytes < 1 || policy.KeepRecent < 0 || policy.InputTokens < 0 ||
		policy.InputBytes <= policy.OverheadBytes+2*policy.SummaryBytes+512 {
		return nil, errors.New("invalid context allowance")
	}
	ctx, cancel := context.WithCancel(context.Background())
	a := &Agent{
		model: model, summarizer: options.Summarizer, limits: limits, policy: policy,
		tools: make(map[string]Tool), runs: make(map[string]*run), conversations: make(map[string]*conversation),
		receipts: make(map[string]admission), ctx: ctx, cancel: cancel, closeDone: make(chan struct{}),
	}
	if a.summarizer == nil {
		a.summarizer, _ = model.(Summarizer)
	}
	if options.SystemPrompt != "" {
		if err := a.RegisterPrompt(options.SystemPrompt); err != nil {
			cancel()
			return nil, err
		}
	}
	for _, tool := range options.Tools {
		if err := a.RegisterTool(tool); err != nil {
			cancel()
			return nil, err
		}
	}
	return a, nil
}

func (a *Agent) RegisterPrompt(prompt string) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.closed {
		return ErrClosed
	}
	if a.promptFrozen {
		return errors.New("register prompts before the first submission")
	}
	if strings.TrimSpace(prompt) == "" {
		return errors.New("prompt must be nonempty")
	}
	if a.prompt != "" {
		a.prompt += "\n\n"
	}
	a.prompt += prompt
	return nil
}

// Tools returns a copy of the registered public definitions.
func (a *Agent) Tools() []ToolDefinition {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.definitions()
}

func (a *Agent) RegisterTool(tool Tool) error {
	def, err := normalize(tool.Parameters)
	if err != nil {
		return fmt.Errorf("tool parameters: %w", err)
	}
	tool.Parameters, _ = def.(map[string]any)
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.closed {
		return ErrClosed
	}
	if strings.TrimSpace(tool.Name) == "" || tool.Handler == nil {
		return errors.New("tool needs a name and handler")
	}
	if _, exists := a.tools[tool.Name]; exists {
		return errors.New("tool names must be unique")
	}
	a.tools[tool.Name] = tool
	a.toolOrder = append(a.toolOrder, tool.Name)
	return nil
}

// Submit acknowledges admission, independently of model completion.
func (a *Agent) Submit(input Input) (Receipt, error) {
	content, err := normalize(input.Content)
	if err != nil {
		return Receipt{}, fmt.Errorf("input must be JSON: %w", err)
	}
	input.Content = content
	if input.Source == "" {
		input.Source = "user"
	}
	if (input.Source != "user" && input.Source != "external") || (input.Steer && input.Source != "user") {
		return Receipt{}, errors.New("invalid input source or steering flag")
	}
	if input.MessageID == "" {
		input.MessageID = id()
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.closed {
		return Receipt{}, ErrClosed
	}
	if previous, ok := a.receipts[input.MessageID]; ok {
		old, receipt := previous.input, previous.receipt
		if input.Source != old.Source || input.Steer != old.Steer || !jsonEqual(input.Content, old.Content) ||
			(input.RunID != "" && input.RunID != receipt.RunID) ||
			(input.ConversationID != "" && input.ConversationID != receipt.ConversationID) {
			return Receipt{}, errors.New("message ID reused with different content or run")
		}
		receipt.Duplicate = true
		return receipt, nil
	}

	var r *run
	if input.RunID != "" {
		r = a.runs[input.RunID]
		if r == nil {
			return Receipt{}, ErrNotFound
		}
		if input.ConversationID != "" && r.view.ConversationID != input.ConversationID {
			return Receipt{}, errors.New("run belongs to another conversation")
		}
	} else {
		r = a.conversationRun(input.ConversationID)
	}
	if r.view.State.Terminal() || r.view.CancelRequested {
		return Receipt{}, errors.New("run is closed")
	}
	a.promptFrozen = true
	a.admit(r, Message{Source: input.Source, Content: input.Content, MessageID: input.MessageID, Steer: input.Steer})
	receipt := Receipt{RunID: r.view.RunID, ConversationID: r.view.ConversationID, MessageID: input.MessageID, InputVersion: r.view.InputVersion}
	a.receipts[input.MessageID] = admission{input, receipt}
	a.drive(r)
	return receipt, nil
}

func (a *Agent) conversationRun(conversationID string) *run {
	if conversationID == "" {
		conversationID = id()
	}
	c := a.conversations[conversationID]
	if c == nil {
		c = &conversation{history: History{Messages: []Message{}}}
		a.conversations[conversationID] = c
	}
	if c.active != "" {
		return a.runs[c.active]
	}
	runID := id()
	ctx, cancel := context.WithCancel(a.ctx)
	r := &run{
		view: Snapshot{RunID: runID, ConversationID: conversationID, State: Ready, Context: copyHistory(c.history),
			SystemPrompt: a.prompt, Inputs: []Message{}, Pending: []Operation{}, Completed: []Operation{},
			Usage:        map[string]any{"prompt_tokens": 0, "completion_tokens": 0, "known": true},
			UsageReports: UsageReports{Fields: map[string]int{}}},
		subs: make(map[*Subscription]struct{}), done: make(chan struct{}), ctx: ctx, cancel: cancel,
		sequence: c.sequence, contextLimit: a.policy.InputBytes, waiting: make(map[string]bool),
		summaryCache: make(map[summaryKey]string),
	}
	c.active = runID
	a.runs[runID] = r
	return r
}

func (a *Agent) Query(runID string, after ...int) (Snapshot, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	r := a.runs[runID]
	if r == nil {
		return Snapshot{}, ErrNotFound
	}
	if err := checkCursor(r, after); err != nil {
		return Snapshot{}, err
	}
	view := a.snapshot(r)
	if len(after) == 1 {
		view.Events = make([]Event, 0, len(r.events)-after[0])
		for _, event := range r.events[after[0]:] {
			view.Events = append(view.Events, copyEvent(event))
		}
	}
	return view, nil
}

func (a *Agent) Wait(ctx context.Context, runID string) (Snapshot, error) {
	a.mu.Lock()
	r := a.runs[runID]
	a.mu.Unlock()
	if r == nil {
		return Snapshot{}, ErrNotFound
	}
	select {
	case <-ctx.Done():
		return Snapshot{}, ctx.Err()
	case <-r.done:
		a.mu.Lock()
		defer a.mu.Unlock()
		return a.snapshot(r), nil
	}
}

func (a *Agent) Ask(ctx context.Context, runID, question string) (Decision, error) {
	if strings.TrimSpace(question) == "" {
		return Decision{}, errors.New("side question must be nonempty")
	}
	a.mu.Lock()
	r := a.runs[runID]
	if a.closed || r == nil {
		err := ErrNotFound
		if a.closed {
			err = ErrClosed
		}
		a.mu.Unlock()
		return Decision{}, err
	}
	view := a.snapshot(r)
	view.SideQuestion, view.Feedback = true, nil
	view.Context.Messages = append(view.Context.Messages, Message{ID: r.sequence + 1, Source: "user", Content: question})
	view.Inputs = append(view.Inputs, Message{Seq: view.ConsumedVersion + 1, Source: "user", Content: question})
	callCtx, cancel := context.WithTimeout(ctx, a.limits.ModelTimeout)
	stop := context.AfterFunc(a.ctx, cancel)
	a.effects.Add(1)
	a.mu.Unlock()
	defer a.effects.Done()
	defer cancel()
	defer stop()
	decision, err := a.decide(callCtx, view, nil)
	if err != nil {
		return Decision{}, err
	}
	if err := callCtx.Err(); err != nil {
		return Decision{}, err
	}
	if (decision.FinishReason != "" && decision.FinishReason != "stop") || strings.TrimSpace(decision.Content) == "" ||
		len(decision.Calls) != 0 || decision.Wait || decision.WaitFor != nil {
		return Decision{}, &ModelError{Message: "side question requires a complete text answer", Kind: InvalidResponse, Usage: decision.Usage}
	}
	return decision, nil
}

func (a *Agent) Cancel(runID string) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	r := a.runs[runID]
	if r == nil {
		return ErrNotFound
	}
	if !r.view.State.Terminal() {
		r.view.CancelRequested = true
		a.emit(r, "run.cancel_requested", nil)
		a.finish(r, Cancelled, "")
	}
	return nil
}

func (a *Agent) Close() error {
	a.mu.Lock()
	if a.closed {
		a.mu.Unlock()
		<-a.closeDone
		return a.closeErr
	}
	a.closed = true
	a.cancel()
	for _, r := range a.runs {
		a.finish(r, Cancelled, "")
	}
	a.mu.Unlock()
	a.effects.Wait()
	if model, ok := a.model.(interface{ Close() error }); ok {
		a.closeErr = model.Close()
	}
	close(a.closeDone)
	return a.closeErr
}

func (a *Agent) Prune(keep int, conversationID string) ([]string, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if keep < 0 {
		return nil, errors.New("keep must be nonnegative")
	}
	if conversationID != "" && a.conversations[conversationID] == nil {
		return nil, ErrNotFound
	}
	var runs []*run
	for _, r := range a.runs {
		if r.view.State.Terminal() && (conversationID == "" || r.view.ConversationID == conversationID) {
			runs = append(runs, r)
		}
	}
	slices.SortFunc(runs, func(left, right *run) int { return left.finishedAt.Compare(right.finishedAt) })
	removed := []string{}
	for _, r := range runs[:max(0, len(runs)-keep)] {
		if r.activeEffects == 0 {
			removed = append(removed, r.view.RunID)
			a.drop(r.view.RunID)
		}
	}
	return removed, nil
}

func (a *Agent) Forget(conversationID string) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	c := a.conversations[conversationID]
	if c == nil {
		return ErrNotFound
	}
	if c.active != "" {
		return errors.New("conversation has active work")
	}
	var ids []string
	for key, r := range a.runs {
		if r.view.ConversationID != conversationID {
			continue
		}
		if r.activeEffects != 0 {
			return errors.New("conversation has unfinished effects")
		}
		ids = append(ids, key)
	}
	for _, key := range ids {
		a.drop(key)
	}
	delete(a.conversations, conversationID)
	return nil
}

func (a *Agent) drop(runID string) {
	delete(a.runs, runID)
	for key, admission := range a.receipts {
		if admission.receipt.RunID == runID {
			delete(a.receipts, key)
		}
	}
}

func (a *Agent) snapshot(r *run) Snapshot {
	s := r.view
	s.Cursor = len(r.events)
	s.Inputs = copyMessages(s.Inputs)
	s.Context = copyHistory(s.Context)
	s.Pending = copyOperations(s.Pending)
	s.Completed = copyOperations(s.Completed)
	s.Feedback = copyJSON(s.Feedback)
	s.Usage = copyMap(s.Usage)
	s.UsageReports.Fields = maps.Clone(s.UsageReports.Fields)
	s.WaitingFor = make([]string, 0, len(r.waiting))
	for id := range r.waiting {
		s.WaitingFor = append(s.WaitingFor, id)
	}
	slices.Sort(s.WaitingFor)
	s.Budget = a.budgets(r, 0)
	return s
}

func (a *Agent) budgets(r *run, reserve int) map[string]Budget {
	budget := func(limit, used int, unit string) Budget {
		return Budget{Max: limit, Used: used, Remaining: max(0, limit-used), Unit: unit}
	}
	return map[string]Budget{
		"model_calls":   budget(a.limits.ModelCalls, r.view.ModelCalls+reserve, "attempts"),
		"tool_calls":    budget(a.limits.ToolCalls, r.view.ToolCalls, "calls"),
		"summary_calls": budget(a.limits.SummaryCalls, r.view.SummaryCalls, "attempts"),
		"recoveries":    budget(a.limits.ModelRetries, r.view.Recoveries, "recoveries"),
	}
}

func id() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		panic(err)
	}
	return hex.EncodeToString(b[:])
}

func normalize(value any) (any, error) {
	raw, err := json.Marshal(value)
	if err != nil {
		return nil, err
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	var output any
	return output, decoder.Decode(&output)
}

func jsonEqual(a, b any) bool {
	left, _ := json.Marshal(a)
	right, _ := json.Marshal(b)
	return bytes.Equal(left, right)
}

func copyMap(value map[string]any) map[string]any {
	if value == nil {
		return nil
	}
	result := make(map[string]any, len(value))
	for key, item := range value {
		result[key] = copyJSON(item)
	}
	return result
}

func copyJSON(value any) any {
	switch value := value.(type) {
	case map[string]any:
		return copyMap(value)
	case []Operation:
		return copyOperations(value)
	case []string:
		return slices.Clone(value)
	case []any:
		result := make([]any, len(value))
		for i, item := range value {
			result[i] = copyJSON(item)
		}
		return result
	default:
		return value
	}
}

func copyMessages(messages []Message) []Message {
	result := make([]Message, len(messages))
	for index, message := range messages {
		message.Content = copyJSON(message.Content)
		message.Arguments = copyMap(message.Arguments)
		result[index] = message
	}
	return result
}

func copyHistory(history History) History {
	history.Messages = copyMessages(history.Messages)
	return history
}

func copyOperations(operations []Operation) []Operation {
	result := make([]Operation, len(operations))
	for index, op := range operations {
		op.Arguments = copyMap(op.Arguments)
		result[index] = op
	}
	return result
}
