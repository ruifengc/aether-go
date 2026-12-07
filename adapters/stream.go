package adapters

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"strings"

	aether "github.com/ruifengc/aether-go"
)

type streamCall struct{ name, args strings.Builder }

func readStream(reader io.Reader) (completion, error) {
	var result completion
	var text strings.Builder
	var finish *string
	calls := map[int]*streamCall{}
	lines := []string{}
	eventType := ""
	scanner := bufio.NewScanner(io.LimitReader(reader, 16<<20))
	scanner.Buffer(make([]byte, 16<<10), 2<<20)
	invalid := func() (completion, error) {
		return result, modelError(aether.InvalidResponse, "invalid or incomplete model response stream", result.Usage)
	}
	for scanner.Scan() {
		line := strings.TrimPrefix(scanner.Text(), "\ufeff")
		switch {
		case strings.HasPrefix(line, "data:"):
			lines = append(lines, strings.TrimPrefix(line[5:], " "))
		case strings.HasPrefix(line, "event:"):
			eventType = strings.TrimSpace(line[6:])
		case line == "":
			if eventType == "error" {
				return invalid()
			}
			eventType = ""
			if len(lines) == 0 {
				continue
			}
			frame := strings.Join(lines, "\n")
			lines = lines[:0]
			if frame == "[DONE]" {
				if finish == nil || (*finish == "tool_calls" && len(calls) == 0) {
					return invalid()
				}
				content := text.String()
				toolCalls := make([]struct{ Function functionCall }, 0, len(calls))
				for i := 0; i < len(calls); i++ {
					call := calls[i]
					if call == nil {
						return invalid()
					}
					encoded, _ := json.Marshal(call.args.String())
					toolCalls = append(toolCalls, struct{ Function functionCall }{functionCall{call.name.String(), encoded}})
				}
				result.Choices = append(result.Choices, struct {
					FinishReason string `json:"finish_reason"`
					Message      struct {
						Content   *string
						ToolCalls []struct{ Function functionCall } `json:"tool_calls"`
					}
				}{FinishReason: *finish})
				result.Choices[0].Message.Content = &content
				result.Choices[0].Message.ToolCalls = toolCalls
				return result, nil
			}
			var chunk struct {
				Usage   map[string]any
				Error   json.RawMessage
				Choices []struct {
					Index        *int
					FinishReason *string `json:"finish_reason"`
					Delta        struct {
						Content   string
						ToolCalls []struct {
							Index    *int
							Function functionCall
						} `json:"tool_calls"`
					}
				}
			}
			if len(frame) == 0 || frame[0] != '{' {
				return invalid()
			}
			d := json.NewDecoder(strings.NewReader(frame))
			d.UseNumber()
			if err := d.Decode(&chunk); err != nil || !json.Valid([]byte(frame)) {
				return invalid()
			}
			if chunk.Usage != nil {
				result.Usage = chunk.Usage
			}
			if len(chunk.Error) != 0 {
				return invalid()
			}
			for _, choice := range chunk.Choices {
				if choice.Index == nil || *choice.Index != 0 || finish != nil {
					return invalid()
				}
				text.WriteString(choice.Delta.Content)
				for _, part := range choice.Delta.ToolCalls {
					if part.Index == nil || *part.Index < 0 {
						return invalid()
					}
					position := *part.Index
					if calls[position] == nil {
						calls[position] = &streamCall{}
					}
					call := calls[position]
					call.name.WriteString(part.Function.Name)
					raw := part.Function.Arguments
					switch {
					case len(raw) == 0 || bytes.Equal(raw, []byte("null")):
					case raw[0] == '{':
						call.args.Write(raw)
					case raw[0] == '"':
						var delta string
						if err := json.Unmarshal(raw, &delta); err != nil {
							return invalid()
						}
						call.args.WriteString(delta)
					default:
						return invalid()
					}
				}
				finish = choice.FinishReason
			}
		}
	}
	if err := scanner.Err(); err != nil && err != bufio.ErrTooLong {
		return result, modelError(aether.Transient, "model stream transport error", result.Usage)
	}
	return invalid()
}
