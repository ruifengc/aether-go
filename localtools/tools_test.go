package localtools

import (
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestFileToolsPreserveUTF8AndPermissions(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "note")
	if err := os.WriteFile(path, []byte("abc世界"), 0640); err != nil {
		t.Fatal(err)
	}
	tools, err := New(dir, "read_file", "edit_file", "write_file")
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	part, err := tools[0].Handler(ctx, map[string]any{"path": "note", "limit": json.Number("4")})
	if err != nil {
		t.Fatal(err)
	}
	got := part.(map[string]any)
	if got["next_offset"] != int64(3) || got["content"] != "abc" {
		t.Fatalf("chunk: %v", got)
	}
	_, err = tools[1].Handler(ctx, map[string]any{"path": "note", "old_text": "世界", "new_text": "Go"})
	if err != nil {
		t.Fatal(err)
	}
	_, err = tools[2].Handler(ctx, map[string]any{"path": "nested/note", "content": "记忆"})
	if err != nil {
		t.Fatal(err)
	}
	read, err := os.ReadFile(path)
	if err != nil || string(read) != "abcGo" {
		t.Fatalf("edit: %q, %v", read, err)
	}
	if runtime.GOOS != "windows" {
		info, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		if info.Mode().Perm() != 0640 {
			t.Fatalf("mode = %o", info.Mode().Perm())
		}
	}
}

func TestTerminalBoundsCapture(t *testing.T) {
	if _, err := exec.LookPath("bash"); err != nil {
		t.Skip("bash unavailable")
	}
	tools, err := New(t.TempDir(), "terminal")
	if err != nil {
		t.Fatal(err)
	}
	result, err := tools[0].Handler(context.Background(), map[string]any{
		"command": "printf '%17000s' ' '; printf error >&2",
	})
	if err != nil {
		t.Fatal(err)
	}
	got := result.(map[string]any)
	if got["stderr"] != "error" || got["truncated"] != true || len(got["stdout"].(string)) != 16000 {
		t.Fatalf("capture metadata: %s", strings.TrimSpace(got["stderr"].(string)))
	}
}
