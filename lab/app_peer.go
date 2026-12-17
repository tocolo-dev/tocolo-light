// Measure the pinned TokenEstimate Go API on prepared strings.
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"time"
	"unicode/utf8"

	"github.com/infinigence/tokenestimate"
)

func main() {
	var texts []string
	if len(os.Args) != 3 || os.Args[1] != "kimi" {
		panic("expected one Kimi test file")
	}
	f, err := os.Open(os.Args[2])
	if err != nil {
		panic(err)
	}
	if err = json.NewDecoder(f).Decode(&texts); err != nil {
		panic(err)
	}
	if err = f.Close(); err != nil {
		panic(err)
	}
	base := tokenestimate.NewEstimator()
	sampled := base.WithSampling(1000, 500)
	if base.Name != "kimi-k2" || base.EnableSampling || !sampled.EnableSampling {
		panic("preset changed")
	}
	methods := map[string]func(string) int{
		"estimate": base.Estimate, "sample": sampled.Estimate,
		"bytes4": func(s string) int { return (len(s) + 3) / 4 },
		"chars4": func(s string) int { return (utf8.RuneCountInString(s) + 3) / 4 },
	}
	fmt.Println(len(texts))
	input := bufio.NewReader(os.Stdin)
	for {
		var name string
		var reps int
		_, err = fmt.Fscan(input, &name, &reps)
		if err == io.EOF {
			return
		}
		if err != nil {
			panic(err)
		}
		if name == "verify" {
			fmt.Println(true)
			continue
		}
		fn := methods[name]
		if fn == nil {
			panic("unknown operation")
		}
		if reps == 0 {
			scores := make([]int, len(texts))
			for i, t := range texts {
				scores[i] = fn(t)
			}
			if err = json.NewEncoder(os.Stdout).Encode(scores); err != nil {
				panic(err)
			}
			continue
		}
		total := 0
		start := time.Now()
		for j := 0; j < reps; j++ {
			for _, s := range texts {
				total += fn(s)
			}
		}
		elapsed := time.Since(start)
		if total <= 0 {
			panic("empty score")
		}
		fmt.Println(elapsed.Nanoseconds())
	}
}
