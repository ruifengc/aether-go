# Aether Go

An embeddable Go port of [Aether](https://github.com/ruifengc/aether), a message-driven runtime for LLM agents. A run accepts new messages while a model or tool call is in flight. Its state transitions are ordered, and an older model decision cannot publish output or launch tools after a newer input has been accepted.

```sh
go get github.com/ruifengc/aether-go@v0.1.2
```

```go
import (
    "context"

    "github.com/ruifengc/aether-go"
    "github.com/ruifengc/aether-go/adapters"
)

func run(ctx context.Context, baseURL, apiKey, modelName string) (aether.Snapshot, error) {
    model, err := adapters.NewOpenAI(adapters.OpenAISettings{
        BaseURL: baseURL, APIKey: apiKey, Model: modelName,
    })
    if err != nil {
        return aether.Snapshot{}, err
    }
    agent, err := aether.New(model, aether.Options{})
    if err != nil {
        model.Close()
        return aether.Snapshot{}, err
    }
    defer agent.Close()

    receipt, err := agent.Submit(aether.Input{
        ConversationID: "help", Content: "Explain heat pumps.",
    })
    if err != nil {
        return aether.Snapshot{}, err
    }
    return agent.Wait(ctx, receipt.RunID)
}
```

Submit another message with `RunID: receipt.RunID` while a run is active. Use `ConversationID` to continue a finished conversation. Use `MessageID` when retrying a submission. `Query` and `Subscribe` expose state and events, and `Ask` makes a separate, tool-free request against a snapshot.

The kernel supports tool batches and selective waiting, cancellation, bounded model recovery, and prefix compaction. The optional OpenAI-compatible adapter supports JSON and SSE replies. The optional `localtools` package supplies file, search and terminal handlers. Register only the handlers the application intends to expose.

Run and conversation state live in the process. Model and tool handlers receive a Go context and should honor cancellation. The caller supplies credentials and decides what to persist. `Agent.Close` waits for effects to settle and closes the model.

```sh
go test -race ./...
go vet ./...
```
