//go:build !(aix || darwin || dragonfly || freebsd || linux || netbsd || openbsd || solaris)

package localtools

import "os/exec"

func configureProcess(_ *exec.Cmd) func() { return func() {} }
