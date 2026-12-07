package localtools

import (
	"bytes"
	"context"
	"errors"
	"os/exec"
	"strings"
	"time"
)

type capture struct {
	buffer bytes.Buffer
	total  int
}

func (c *capture) Write(data []byte) (int, error) {
	c.total += len(data)
	keep := min(len(data), 16000-c.buffer.Len())
	_, _ = c.buffer.Write(data[:keep])
	return len(data), nil
}

func (c *capture) text() string {
	return strings.ToValidUTF8(c.buffer.String(), "�")
}

func process(parent context.Context, cwd string, timeout time.Duration, name string, args ...string) (map[string]any, error) {
	ctx, cancel := context.WithTimeout(parent, timeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, name, args...)
	cmd.Dir = cwd
	var stdout, stderr capture
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	cmd.WaitDelay = 750 * time.Millisecond
	cleanup := configureProcess(cmd)
	defer cleanup()
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	err := cmd.Wait()
	if parent.Err() != nil {
		return nil, parent.Err()
	}
	timedOut := errors.Is(ctx.Err(), context.DeadlineExceeded)
	var exitError *exec.ExitError
	if err != nil && !errors.As(err, &exitError) && !errors.Is(err, exec.ErrWaitDelay) && !timedOut {
		return nil, err
	}
	exitCode := cmd.ProcessState.ExitCode()
	return map[string]any{"cwd": cwd, "exit_code": exitCode, "timed_out": timedOut, "stdout": stdout.text(), "stderr": stderr.text(),
		"truncated":    stdout.total > 16000 || stderr.total > 16000,
		"output_bytes": map[string]int{"stdout": stdout.total, "stderr": stderr.total}}, nil
}
