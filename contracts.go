// Package aether runs message-driven model and tool conversations.
package aether

import (
	"context"
	"errors"
	"time"
)

var (
	ErrClosed               = errors.New("agent is closed")
	ErrNotFound             = errors.New("run or conversation not found")
	ErrSubscriptionOverflow = errors.New("subscription overflow: query and replay from a cursor")
)

type State string

const (
	Ready     State = "ready"
	Waiting   State = "waiting"
	Succeeded State = "succeeded"
	Failed    State = "failed"
	Cancelled State = "cancelled"
)

func (s State) Terminal() bool { return s == Succeeded || s == Failed || s == Cancelled }

type Model interface {
	Decide(context.Context, Snapshot, []ToolDefinition) (Decision, error)
}

type Summarizer interface {
	Summarize(ctx context.Context, previous, fragment string, maxBytes int) (Summary, error)
}

type Call struct {
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments"`
}

type Decision struct {
	Content string
	Calls   []Call
	Wait    bool
	// A nil WaitFor waits for all new calls. An empty slice waits for no
	// particular call. Entries are zero-based int indexes or pending IDs.
	WaitFor      []any
	Usage        map[string]any
	FinishReason string
}

type Summary struct {
	Content string
	Usage   map[string]any
}

type ToolDefinition struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
}

type Tool struct {
	ToolDefinition
	Handler func(context.Context, map[string]any) (any, error)
}

type Limits struct {
	ModelCalls, ToolCalls, ToolResultChars, ModelRetries, SummaryCalls int
	ModelTimeout, ToolTimeout, RetryDelay                              time.Duration
}

func DefaultLimits() Limits {
	return Limits{ModelCalls: 10, ToolCalls: 20, ToolResultChars: 1000000, ModelRetries: 3, SummaryCalls: 12, ModelTimeout: 120 * time.Second, ToolTimeout: 30 * time.Second, RetryDelay: 100 * time.Millisecond}
}

type ContextPolicy struct {
	InputBytes, SummaryBytes, KeepRecent, OverheadBytes, InputTokens int
}

func DefaultContextPolicy() ContextPolicy {
	return ContextPolicy{InputBytes: 24000, SummaryBytes: 1200, KeepRecent: 6, OverheadBytes: 2048}
}

type Options struct {
	Limits       *Limits
	Context      *ContextPolicy
	Summarizer   Summarizer
	SystemPrompt string
	Tools        []Tool
}

type Input struct {
	Content                                  any
	RunID, ConversationID, MessageID, Source string
	Steer                                    bool
}

type Receipt struct {
	RunID          string `json:"run_id"`
	MessageID      string `json:"message_id"`
	ConversationID string `json:"conversation_id"`
	InputVersion   int    `json:"input_version"`
	Duplicate      bool   `json:"duplicate"`
}

type Message struct {
	ID          int            `json:"id,omitempty"`
	Seq         int            `json:"seq,omitempty"`
	Source      string         `json:"source"`
	Content     any            `json:"content"`
	RunID       string         `json:"run_id,omitempty"`
	MessageID   string         `json:"message_id,omitempty"`
	InputSeq    int            `json:"input_seq,omitempty"`
	Steer       bool           `json:"steer,omitempty"`
	OperationID string         `json:"operation_id,omitempty"`
	Name        string         `json:"name,omitempty"`
	Arguments   map[string]any `json:"arguments,omitempty"`
}

type History struct {
	Summary  string    `json:"summary"`
	Through  int       `json:"through"`
	Messages []Message `json:"messages"`
}

type Operation struct {
	ID string `json:"id"`
	Call
	Status           string `json:"status,omitempty"`
	ContextMessageID int    `json:"context_message_id,omitempty"`
}

type Budget struct {
	Max       int    `json:"max"`
	Used      int    `json:"used"`
	Remaining int    `json:"remaining"`
	Unit      string `json:"unit"`
}

type Snapshot struct {
	RunID              string            `json:"run_id"`
	ConversationID     string            `json:"conversation_id"`
	State              State             `json:"state"`
	Cursor             int               `json:"cursor"`
	InputVersion       int               `json:"input_version"`
	ConsumedVersion    int               `json:"consumed_version"`
	Inputs             []Message         `json:"inputs"`
	Pending            []Operation       `json:"pending"`
	WaitingFor         []string          `json:"waiting_for"`
	Completed          []Operation       `json:"completed"`
	ModelPending       bool              `json:"model_pending"`
	CancelRequested    bool              `json:"cancel_requested"`
	Output             string            `json:"output,omitempty"`
	Error              string            `json:"error,omitempty"`
	ModelCalls         int               `json:"model_calls"`
	ToolCalls          int               `json:"tool_calls"`
	SummaryCalls       int               `json:"summary_calls"`
	Recoveries         int               `json:"recoveries"`
	Phase              string            `json:"phase,omitempty"`
	Feedback           any               `json:"feedback,omitempty"`
	DiscardedDecisions int               `json:"discarded_decisions"`
	Usage              map[string]any    `json:"usage"`
	UsageReports       UsageReports      `json:"usage_reports"`
	Context            History           `json:"context"`
	Budget             map[string]Budget `json:"budget"`
	SystemPrompt       string            `json:"system_prompt,omitempty"`
	SideQuestion       bool              `json:"side_question,omitempty"`
	Events             []Event           `json:"events,omitempty"`
}

type UsageReports struct {
	Calls  int            `json:"calls"`
	Fields map[string]int `json:"fields"`
}

type Event struct {
	RunID string    `json:"run_id"`
	Seq   int       `json:"seq"`
	Type  string    `json:"type"`
	Data  any       `json:"data"`
	At    time.Time `json:"at"`
}

type ErrorKind string

const (
	Fatal           ErrorKind = "fatal"
	Transient       ErrorKind = "transient"
	ContextLimit    ErrorKind = "context"
	InvalidResponse ErrorKind = "invalid_response"
	Length          ErrorKind = "length"
)

type ModelError struct {
	Message    string
	Kind       ErrorKind
	RetryAfter time.Duration
	Usage      map[string]any
}

func (e *ModelError) Error() string { return e.Message }
