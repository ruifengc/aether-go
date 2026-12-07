// Package localtools provides optional host tools. Callers select and register
// the tools they want the model to use.
package localtools

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	aether "github.com/ruifengc/aether-go"
)

func New(root string, include ...string) ([]aether.Tool, error) {
	if root == "" {
		root = "."
	}
	root, err := resolve(".", root)
	if err != nil {
		return nil, err
	}
	info, err := os.Stat(root)
	if err != nil || !info.IsDir() {
		return nil, errors.New("tool working directory must be a directory")
	}
	var writes sync.Mutex
	text := map[string]string{"type": "string"}
	integer := map[string]string{"type": "integer"}
	available := []aether.Tool{
		define("terminal", "Run one Bash command at an explicit working directory.", []string{"command"},
			map[string]any{"command": text, "workdir": text, "timeout_seconds": map[string]string{"type": "number"}},
			func(ctx context.Context, args map[string]any) (any, error) {
				command, err := argument(args, "command", "")
				if err != nil || strings.TrimSpace(command) == "" {
					return nil, errors.New("command must be nonempty text")
				}
				dir, err := argument(args, "workdir", ".")
				if err != nil {
					return nil, err
				}
				target, err := resolve(root, dir)
				if err != nil {
					return nil, err
				}
				timeout := 20 * time.Second
				if value, ok := args["timeout_seconds"]; ok {
					number, ok := value.(json.Number)
					if !ok {
						return nil, errors.New("invalid timeout_seconds")
					}
					seconds, err := number.Float64()
					if err != nil || !(seconds > 0 && seconds <= 120) {
						return nil, errors.New("timeout must be between 0 and 120 seconds")
					}
					timeout = time.Duration(seconds * float64(time.Second))
				}
				return process(ctx, target, timeout, "bash", "-c", command)
			}),
		define("read_file", "Read UTF-8 text by byte range. Use next_offset to continue.", []string{"path"},
			map[string]any{"path": text, "offset": integer, "limit": integer},
			func(_ context.Context, args map[string]any) (any, error) {
				path, err := pathArgument(root, args, "path", "")
				if err != nil {
					return nil, err
				}
				offset, err := intArg(args, "offset", 0, 0, 1<<62)
				if err != nil {
					return nil, err
				}
				limit, err := intArg(args, "limit", 20000, 4, 100000)
				if err != nil {
					return nil, err
				}
				return read(path, offset, limit)
			}),
		define("write_file", "Create or replace a UTF-8 file.", []string{"path", "content"},
			map[string]any{"path": text, "content": text},
			func(_ context.Context, args map[string]any) (any, error) {
				path, err := pathArgument(root, args, "path", "")
				if err != nil {
					return nil, err
				}
				content, err := requiredText(args, "content")
				if err != nil {
					return nil, err
				}
				writes.Lock()
				defer writes.Unlock()
				if err := write(path, content); err != nil {
					return nil, err
				}
				return map[string]any{"path": path, "bytes_written": len(content)}, nil
			}),
		define("edit_file", "Replace one exact occurrence of old_text.", []string{"path", "old_text", "new_text"},
			map[string]any{"path": text, "old_text": text, "new_text": text},
			func(_ context.Context, args map[string]any) (any, error) {
				path, err := pathArgument(root, args, "path", "")
				if err != nil {
					return nil, err
				}
				oldText, err := requiredText(args, "old_text")
				if err != nil || oldText == "" {
					return nil, errors.New("old_text must be nonempty text")
				}
				newText, err := requiredText(args, "new_text")
				if err != nil {
					return nil, err
				}
				writes.Lock()
				defer writes.Unlock()
				data, err := os.ReadFile(path)
				if err != nil {
					return nil, err
				}
				if !utf8.Valid(data) {
					return nil, errors.New("file must be UTF-8")
				}
				if count := strings.Count(string(data), oldText); count != 1 {
					return nil, fmt.Errorf("old_text must match exactly once; found %d", count)
				}
				if err := write(path, strings.Replace(string(data), oldText, newText, 1)); err != nil {
					return nil, err
				}
				return map[string]any{"path": path, "replacements": 1}, nil
			}),
		define("search_files", "Search literal text with rg and optional glob.", []string{"pattern"},
			map[string]any{"pattern": text, "path": text, "glob": text},
			func(ctx context.Context, args map[string]any) (any, error) {
				pattern, err := argument(args, "pattern", "")
				if err != nil || pattern == "" {
					return nil, errors.New("pattern must be nonempty")
				}
				path, err := pathArgument(root, args, "path", ".")
				if err != nil {
					return nil, err
				}
				argv := []string{"--fixed-strings", "--line-number", "--no-heading", "--color", "never"}
				if _, ok := args["glob"]; ok {
					glob, err := requiredText(args, "glob")
					if err != nil {
						return nil, err
					}
					argv = append(argv, "--glob", glob)
				}
				result, err := process(ctx, root, 20*time.Second, "rg", append(argv, "--", pattern, path)...)
				if err != nil {
					return nil, err
				}
				result["no_matches"] = result["exit_code"] == 1 && result["timed_out"] == false
				return result, nil
			}),
	}
	if include == nil {
		return available, nil
	}
	selected := []aether.Tool{}
	seen := make(map[string]bool, len(include))
	for _, name := range include {
		if seen[name] {
			return nil, fmt.Errorf("duplicate local tool: %s", name)
		}
		seen[name] = true
		found := false
		for _, tool := range available {
			if tool.Name == name {
				selected = append(selected, tool)
				found = true
				break
			}
		}
		if !found {
			return nil, fmt.Errorf("unknown local tool: %s", name)
		}
	}
	return selected, nil
}

func define(name, description string, required []string, properties map[string]any, handler func(context.Context, map[string]any) (any, error)) aether.Tool {
	return aether.Tool{ToolDefinition: aether.ToolDefinition{Name: name, Description: description,
		Parameters: map[string]any{"type": "object", "properties": properties, "required": required, "additionalProperties": false}},
		Handler: func(ctx context.Context, args map[string]any) (any, error) {
			for key := range args {
				if _, ok := properties[key]; !ok {
					return nil, fmt.Errorf("unknown argument: %s", key)
				}
			}
			return handler(ctx, args)
		}}
}

func requiredText(args map[string]any, name string) (string, error) {
	if value, ok := args[name].(string); ok {
		return value, nil
	}
	return "", fmt.Errorf("%s must be text", name)
}

func argument(args map[string]any, name, fallback string) (string, error) {
	if _, ok := args[name]; !ok {
		return fallback, nil
	}
	return requiredText(args, name)
}

func intArg(args map[string]any, name string, fallback, low, high int64) (int64, error) {
	raw, exists := args[name]
	if !exists {
		return fallback, nil
	}
	if value, ok := raw.(json.Number); ok {
		if parsed, err := value.Int64(); err == nil && parsed >= low && parsed <= high {
			return parsed, nil
		}
	}
	return 0, fmt.Errorf("invalid %s", name)
}

func pathArgument(root string, args map[string]any, name, fallback string) (string, error) {
	value, err := argument(args, name, fallback)
	if err != nil {
		return "", err
	}
	return resolve(root, value)
}

func resolve(root, path string) (string, error) {
	if path == "" {
		return "", errors.New("path must be nonempty")
	}
	if path == "~" || strings.HasPrefix(path, "~/") {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", err
		}
		path = filepath.Join(home, strings.TrimPrefix(path, "~"))
	}
	if !filepath.IsAbs(path) {
		path = filepath.Join(root, path)
	}
	path, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	target := path
	var suffix []string
	for {
		resolved, err := filepath.EvalSymlinks(target)
		if err == nil {
			for i := len(suffix) - 1; i >= 0; i-- {
				resolved = filepath.Join(resolved, suffix[i])
			}
			return resolved, nil
		}
		if !errors.Is(err, os.ErrNotExist) {
			return "", err
		}
		if entry, statErr := os.Lstat(target); statErr == nil && entry.Mode()&os.ModeSymlink != 0 {
			return "", err
		}
		parent := filepath.Dir(target)
		if parent == target {
			return "", err
		}
		suffix = append(suffix, filepath.Base(target))
		target = parent
	}
}

func read(path string, offset, limit int64) (any, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, errors.New("read_file requires a regular file")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	if _, err := f.Seek(offset, io.SeekStart); err != nil {
		return nil, err
	}
	data, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil {
		return nil, err
	}
	more := int64(len(data)) > limit
	if more {
		data = data[:limit]
	}
	if bytes.IndexByte(data, 0) >= 0 {
		return nil, errors.New("file must be UTF-8 text")
	}
	if !utf8.Valid(data) && more {
		pos := len(data) - 1
		for pos >= 0 && !utf8.RuneStart(data[pos]) {
			pos--
		}
		if pos >= 0 && !utf8.FullRune(data[pos:]) {
			data = data[:pos]
		}
	}
	if !utf8.Valid(data) {
		return nil, errors.New("file must be UTF-8; offset must be a character boundary")
	}
	var next any
	if more {
		next = offset + int64(len(data))
	}
	return map[string]any{"path": path, "content": string(data), "offset": offset, "next_offset": next, "truncated": more}, nil
}

func write(path, content string) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return err
	}
	mode := os.FileMode(0600)
	if info, err := os.Stat(path); err == nil {
		mode = info.Mode().Perm()
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	f, err := os.CreateTemp(dir, ".aether-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	_, writeErr := f.WriteString(content)
	chmodErr := f.Chmod(mode)
	if err := errors.Join(writeErr, chmodErr, f.Close()); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}
