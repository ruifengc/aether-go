package adapters

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/ruifengc/aether-go"
)

func TestCompletionAndSummarize(t *testing.T) {
	requests := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests++
		if r.URL.Path != "/v1/chat/completions" || r.Header.Get("Authorization") != "Bearer test-value" {
			t.Errorf("unexpected request metadata")
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			w.WriteHeader(400)
			return
		}
		if requests == 1 && (body["tools"] == nil || r.Header.Get("X-Session-ID") == "") {
			t.Error("missing tools or cache header")
		}
		if requests == 2 && body["tools"] != nil {
			t.Error("summary unexpectedly exposes tools")
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"choices":[{"finish_reason":"stop","message":{"content":"hello"}}],"usage":{"prompt_tokens":2,"completion_tokens":1}}`)
	}))
	defer server.Close()
	record := filepath.Join(t.TempDir(), "model.jsonl")
	m, err := NewOpenAI(OpenAISettings{APIKey: "test-value", BaseURL: server.URL + "/v1", Model: "fixture", Provider: "tencent", RecordPath: record})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	got, err := m.Decide(context.Background(), aether.Snapshot{ConversationID: "中文"}, nil)
	if err != nil || got.Content != "hello" || got.Usage["prompt_tokens"] != json.Number("2") {
		t.Fatalf("answer: %+v, %v", got, err)
	}
	sum, err := m.Summarize(context.Background(), "old", "new", 100)
	if err != nil || sum.Content != "hello" {
		t.Fatalf("summary: %+v, %v", sum, err)
	}
	data, err := os.ReadFile(record)
	if err != nil || strings.Count(string(data), "\n") != 2 || strings.Contains(string(data), "test-value") || strings.Contains(string(data), server.URL) {
		t.Fatal("record should hold two requests without credentials or endpoint")
	}
}

func TestSSEToolAssemblyAndIncompleteStream(t *testing.T) {
	var stream atomic.Bool
	stream.Store(true)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintln(w, `data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"hello","arguments":"{\"name\":"}}]}}]}`)
		fmt.Fprintln(w)
		fmt.Fprintln(w, `data: {"choices":[{"index":0,"finish_reason":"tool_calls","delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"world\"}"}}]}}]}`)
		fmt.Fprintln(w)
		if stream.Load() {
			fmt.Fprint(w, "data: [DONE]\n\n")
		}
	}))
	defer server.Close()
	m, err := NewOpenAI(OpenAISettings{BaseURL: server.URL, Model: "fixture", Stream: true})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	got, err := m.Decide(context.Background(), aether.Snapshot{}, nil)
	if err != nil || len(got.Calls) != 1 || got.Calls[0].Arguments["name"] != "world" {
		t.Fatalf("stream: %+v, %v", got, err)
	}
	stream.Store(false)
	_, err = m.Decide(context.Background(), aether.Snapshot{}, nil)
	var failure *aether.ModelError
	if !errors.As(err, &failure) || failure.Kind != aether.InvalidResponse {
		t.Fatalf("incomplete stream: %v", err)
	}
}
