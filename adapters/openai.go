// Package adapters connects Aether to model providers.
package adapters

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	aether "github.com/ruifengc/aether-go"
)

type OpenAISettings struct {
	APIKey, BaseURL, Model, Provider, Reasoning string
	Thinking                                    *bool
	DisableTools, Stream, OmitStreamUsage       bool
	MaxTokensField, RecordPath                  string
	MaxTokens, MaxOutputTokens                  int
	Timeout                                     time.Duration
}

type OpenAIModel struct {
	settings OpenAISettings
	client   *http.Client
	closed   atomic.Bool
	recordMu sync.Mutex
}

var cacheID = regexp.MustCompile(`^[A-Za-z0-9_.:-]{1,128}$`)

func NewOpenAI(settings OpenAISettings) (*OpenAIModel, error) {
	endpoint, err := url.Parse(settings.BaseURL)
	if err != nil || endpoint.Host == "" || (endpoint.Scheme != "http" && endpoint.Scheme != "https") ||
		endpoint.User != nil || endpoint.RawQuery != "" || endpoint.Fragment != "" || strings.TrimSpace(settings.Model) == "" {
		return nil, errors.New("an HTTP model base URL and model name are required")
	}
	if settings.MaxTokensField == "" {
		settings.MaxTokensField = "max_tokens"
	}
	if settings.MaxTokensField != "max_tokens" && settings.MaxTokensField != "max_completion_tokens" {
		return nil, errors.New("invalid max token field")
	}
	if settings.MaxTokens == 0 {
		settings.MaxTokens = 1536
	}
	if settings.MaxOutputTokens == 0 {
		settings.MaxOutputTokens = 8192
	}
	if settings.Timeout == 0 {
		settings.Timeout = 110 * time.Second
	}
	if settings.MaxTokens < 1 || settings.MaxOutputTokens < settings.MaxTokens || settings.Timeout < 0 {
		return nil, errors.New("invalid model output budget or timeout")
	}
	if settings.Thinking != nil {
		value := *settings.Thinking
		settings.Thinking = &value
	}
	transport := http.DefaultTransport.(*http.Transport).Clone()
	return &OpenAIModel{settings: settings, client: &http.Client{
		Transport: transport, Timeout: settings.Timeout,
		CheckRedirect: func(_ *http.Request, _ []*http.Request) error { return http.ErrUseLastResponse },
	}}, nil
}

func (m *OpenAIModel) Close() error {
	if !m.closed.Swap(true) {
		m.client.CloseIdleConnections()
	}
	return nil
}

type requestState struct {
	Context   aether.History           `json:"context"`
	Pending   []aether.Operation       `json:"pending"`
	Completed []aether.Operation       `json:"completed"`
	Budget    map[string]aether.Budget `json:"budget"`
	Feedback  any                      `json:"feedback,omitempty"`
}

func (m *OpenAIModel) Decide(ctx context.Context, snapshot aether.Snapshot, defs []aether.ToolDefinition) (aether.Decision, error) {
	system := protocolPrompt
	if snapshot.SideQuestion {
		system = sideQuestionPrompt
	}
	if snapshot.SystemPrompt != "" {
		system += "\n\nApplication instructions:\n" + snapshot.SystemPrompt
	}
	state := requestState{snapshot.Context, snapshot.Pending, snapshot.Completed, snapshot.Budget, snapshot.Feedback}
	tokens := m.settings.MaxTokens
	if snapshot.Feedback != nil {
		tokens = min(m.settings.MaxOutputTokens, tokens*(1<<min(max(0, snapshot.Recoveries), 4)))
	}
	payload, err := m.payload(system, state, tokens)
	if err != nil {
		return aether.Decision{}, err
	}
	if !snapshot.SideQuestion && !m.settings.DisableTools {
		tools := []map[string]any{}
		for _, tool := range defs {
			if tool.Name == "await_input" {
				return aether.Decision{}, modelError(aether.Fatal, "await_input is reserved", nil)
			}
			tools = append(tools, map[string]any{"type": "function", "function": tool})
		}
		properties := map[string]any{"wait_for": map[string]any{"type": "array", "items": map[string]any{
			"anyOf": []any{map[string]any{"type": "integer", "minimum": 0}, map[string]string{"type": "string"}},
		}}}
		wait := aether.ToolDefinition{Name: "await_input", Description: "Wait for input or selected tool results.", Parameters: map[string]any{
			"type": "object", "properties": properties, "additionalProperties": false,
		}}
		payload["tools"] = append(tools, map[string]any{"type": "function", "function": wait})
		payload["tool_choice"] = "auto"
	}
	if snapshot.ConversationID != "" && m.settings.Provider == "tencent" {
		key := snapshot.ConversationID
		if !cacheID.MatchString(key) {
			key = fmt.Sprintf("%x", sha256.Sum256([]byte(key)))
		}
		payload["prompt_cache_key"] = key
	}
	result, err := m.request(ctx, payload)
	if err != nil {
		return aether.Decision{}, err
	}
	decision, err := parseDecision(result)
	if err == nil && m.settings.DisableTools && (len(decision.Calls) > 0 || decision.Wait || decision.WaitFor != nil) {
		return aether.Decision{}, modelError(aether.InvalidResponse, "tools are disabled", decision.Usage)
	}
	return decision, err
}

func (m *OpenAIModel) Summarize(ctx context.Context, previous, fragment string, maxBytes int) (aether.Summary, error) {
	state := map[string]string{"previous_summary": previous, "next_fragment": fragment,
		"instruction": fmt.Sprintf("Return only the updated summary. As a JSON string it must fit within %d UTF-8 bytes.", maxBytes)}
	payload, err := m.payload(summaryPrompt, state, m.settings.MaxOutputTokens)
	if err != nil {
		return aether.Summary{}, err
	}
	result, err := m.request(ctx, payload)
	if err != nil {
		return aether.Summary{}, err
	}
	if len(result.Choices) != 1 || result.Choices[0].FinishReason != "stop" ||
		result.Choices[0].Message == nil || result.Choices[0].Message.Content == nil || len(result.Choices[0].Message.ToolCalls) != 0 {
		return aether.Summary{}, modelError(aether.InvalidResponse, "invalid or truncated summary", result.Usage)
	}
	return aether.Summary{Content: *result.Choices[0].Message.Content, Usage: result.Usage}, nil
}

func (m *OpenAIModel) payload(system string, state any, tokens int) (map[string]any, error) {
	input, err := json.Marshal(state)
	if err != nil {
		return nil, err
	}
	payload := map[string]any{
		"model": m.settings.Model, m.settings.MaxTokensField: tokens,
		"messages": []map[string]string{{"role": "system", "content": system}, {"role": "user", "content": string(input)}},
	}
	if m.settings.Thinking != nil {
		value := "disabled"
		if *m.settings.Thinking {
			value = "enabled"
		}
		payload["thinking"] = map[string]string{"type": value}
	}
	if m.settings.Reasoning != "" && (m.settings.Thinking == nil || *m.settings.Thinking) {
		payload["reasoning_effort"] = m.settings.Reasoning
	}
	if m.settings.Stream {
		payload["stream"] = true
		if !m.settings.OmitStreamUsage {
			payload["stream_options"] = map[string]bool{"include_usage": true}
		}
	}
	return payload, nil
}

type functionCall struct {
	Name      string
	Arguments json.RawMessage
}

type toolCall struct {
	Function functionCall
}

type completionMessage struct {
	Content   *string
	ToolCalls []toolCall `json:"tool_calls"`
}

type completionChoice struct {
	FinishReason string `json:"finish_reason"`
	Message      *completionMessage
}

type completion struct {
	Choices []completionChoice
	Usage   map[string]any
}

func parseDecision(response completion) (aether.Decision, error) {
	invalid := func() (aether.Decision, error) {
		return aether.Decision{}, modelError(aether.InvalidResponse, "invalid model response or tool arguments", response.Usage)
	}
	if len(response.Choices) != 1 {
		return invalid()
	}
	choice := response.Choices[0]
	d := aether.Decision{FinishReason: choice.FinishReason, Usage: response.Usage}
	if d.FinishReason == "" {
		d.FinishReason = "unknown"
	}
	if d.FinishReason == "length" {
		return d, nil
	}
	if choice.Message == nil {
		return invalid()
	}
	if choice.Message.Content != nil {
		d.Content = *choice.Message.Content
	}
	seenWait := false
	for _, call := range choice.Message.ToolCalls {
		f := call.Function
		if f.Name == "" {
			return invalid()
		}
		args, err := parseArgs(f.Arguments)
		if err != nil {
			return invalid()
		}
		if f.Name != "await_input" {
			d.Calls = append(d.Calls, aether.Call{Name: f.Name, Arguments: args})
			continue
		}
		if seenWait {
			return invalid()
		}
		seenWait = true
		raw, hasWait := args["wait_for"]
		if !hasWait {
			if len(args) > 0 {
				return invalid()
			}
			d.Wait = true
			continue
		}
		refs, ok := raw.([]any)
		if !ok || len(args) != 1 {
			return invalid()
		}
		d.WaitFor = make([]any, 0, len(refs))
		for _, ref := range refs {
			switch v := ref.(type) {
			case string:
				d.WaitFor = append(d.WaitFor, v)
			case json.Number:
				n, err := v.Int64()
				if err != nil || int64(int(n)) != n {
					return invalid()
				}
				d.WaitFor = append(d.WaitFor, int(n))
			default:
				return invalid()
			}
		}
	}
	return d, nil
}

func parseArgs(raw json.RawMessage) (map[string]any, error) {
	if len(raw) == 0 || bytes.Equal(raw, []byte("null")) {
		return map[string]any{}, nil
	}
	if raw[0] == '"' {
		var text string
		if err := json.Unmarshal(raw, &text); err != nil {
			return nil, err
		}
		if text == "" {
			return map[string]any{}, nil
		}
		raw = []byte(text)
	}
	var parsed map[string]any
	if !json.Valid(raw) {
		return nil, errors.New("malformed JSON")
	}
	d := json.NewDecoder(bytes.NewReader(raw))
	d.UseNumber()
	if err := d.Decode(&parsed); err != nil {
		return nil, err
	}
	if parsed == nil {
		return nil, errors.New("expected JSON object")
	}
	return parsed, nil
}

func (m *OpenAIModel) request(ctx context.Context, payload map[string]any) (result completion, failure error) {
	if m.settings.RecordPath != "" {
		started := time.Now()
		defer func() {
			var response any = result
			if failure != nil {
				response = map[string]any{"error": failure.Error(), "usage": result.Usage}
			}
			if err := m.record(payload, response, time.Since(started)); err != nil && failure == nil {
				failure = modelError(aether.Fatal, "cannot write model request record", result.Usage)
			}
		}()
	}
	if m.closed.Load() {
		return result, modelError(aether.Fatal, "model is closed", nil)
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return result, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(m.settings.BaseURL, "/")+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return result, modelError(aether.Fatal, "invalid model endpoint", nil)
	}
	req.Header.Set("Content-Type", "application/json")
	if m.settings.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+m.settings.APIKey)
	}
	if key, ok := payload["prompt_cache_key"].(string); ok {
		req.Header.Set("X-Session-ID", key)
	}
	res, err := m.client.Do(req)
	if err != nil {
		return result, modelError(aether.Transient, "model transport error", nil)
	}
	defer res.Body.Close()
	if res.StatusCode < 200 || res.StatusCode >= 300 {
		return result, httpError(res)
	}
	if m.settings.Stream && strings.HasPrefix(strings.ToLower(res.Header.Get("Content-Type")), "text/event-stream") {
		return readStream(res.Body)
	}
	limited := &io.LimitedReader{R: res.Body, N: (16 << 20) + 1}
	d := json.NewDecoder(limited)
	d.UseNumber()
	if err := d.Decode(&result); err != nil {
		return result, modelError(aether.InvalidResponse, "invalid model JSON", nil)
	}
	if err := d.Decode(new(any)); !errors.Is(err, io.EOF) || limited.N == 0 {
		return result, modelError(aether.InvalidResponse, "invalid or oversized model response", result.Usage)
	}
	return result, nil
}

// Traffic recording is opt-in. Requests exclude transport settings and headers.
func (m *OpenAIModel) record(payload map[string]any, response any, elapsed time.Duration) error {
	m.recordMu.Lock()
	defer m.recordMu.Unlock()
	path := m.settings.RecordPath
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	writeErr := json.NewEncoder(f).Encode(map[string]any{
		"request": payload, "response": response, "elapsed_s": elapsed.Seconds(),
	})
	return errors.Join(writeErr, f.Close())
}

func modelError(kind aether.ErrorKind, message string, usage map[string]any) *aether.ModelError {
	return &aether.ModelError{Kind: kind, Message: message, Usage: usage}
}

func httpError(res *http.Response) error {
	kind := aether.Fatal
	switch res.StatusCode {
	case 408, 429, 500, 502, 503, 504:
		kind = aether.Transient
	case 413:
		kind = aether.ContextLimit
	case 400:
		body, _ := io.ReadAll(io.LimitReader(res.Body, 32<<10))
		lower := strings.ToLower(string(body))
		for _, part := range []string{"context_length_exceeded", "maximum context", "context window", "context length", "too many tokens"} {
			if strings.Contains(lower, part) {
				kind = aether.ContextLimit
				break
			}
		}
	}
	problem := modelError(kind, fmt.Sprintf("model HTTP %d", res.StatusCode), map[string]any{})
	value := res.Header.Get("Retry-After")
	if seconds, err := strconv.ParseFloat(value, 64); err == nil && !math.IsNaN(seconds) {
		problem.RetryAfter = time.Duration(min(30, max(0, seconds)) * float64(time.Second))
	} else if at, err := http.ParseTime(value); err == nil {
		problem.RetryAfter = min(30*time.Second, max(0, time.Until(at)))
	}
	return problem
}
