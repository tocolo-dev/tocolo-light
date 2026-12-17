// Compare the Go library and cgo on the same borrowed Go strings.
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	light "application/light"
	"github.com/infinigence/tokenestimate"
)

type item struct {
	text  string
	valid light.Valid
}

func require[T any](v T, e error) T {
	if e != nil {
		panic(e)
	}
	return v
}

func main() {
	if len(os.Args) < 3 || os.Args[1] != "kimi" {
		panic("expected Kimi and one or more data files")
	}
	var inputs []item
	for _, p := range os.Args[2:] {
		raw := require(os.ReadFile(p))
		var texts []string
		if err := json.Unmarshal(raw, &texts); err != nil {
			panic(err)
		}
		for _, s := range texts {
			inputs = append(inputs, item{s, require(light.Validate(s))})
		}
	}
	base := tokenestimate.NewEstimator()
	sampled := base.WithSampling(1000, 500)
	if base.Name != "kimi-k2" || base.EnableSampling || !sampled.EnableSampling {
		panic("wrong preset")
	}
	fast := require(light.New("kimi", light.Fast))
	balanced := require(light.New("moonshotai/Kimi-K2.6", light.Balanced))
	ops := map[string]func(item) int{
		"bytes4":   func(v item) int { return (len(v.text) + 3) / 4 },
		"chars4":   func(v item) int { return (utf8.RuneCountInString(v.text) + 3) / 4 },
		"estimate": func(v item) int { return base.Estimate(v.text) },
		"sample":   func(v item) int { return sampled.Estimate(v.text) },
	}
	add := func(mode string, e light.Estimator) {
		ops["go_"+mode] = func(v item) int { return int(require(e.Tokens(v.text))) }
		ops["scalar_"+mode] = func(v item) int { return require(e.Checked(v.text)) }
		ops["reuse_"+mode] = func(v item) int { return require(e.Reuse(v.valid)) }
		ops["validate_"+mode] = func(v item) int { return require(e.Reuse(require(light.Validate(v.text)))) }
	}
	add("fast", fast)
	add("balanced", balanced)
	verify := func() {
		if _, err := light.New("o200k", light.Fast); err == nil {
			panic("wrong family accepted")
		}
		if _, err := light.New("kimi", 2); err == nil {
			panic("wrong mode accepted")
		}
		for _, e := range []light.Estimator{fast, balanced} {
			if e.Family() != "kimi" || require(e.Reuse(light.Valid{})) != 0 {
				panic("bad family or empty result")
			}
			for _, bad := range []string{"\xff", "\xed\xa0\x80", strings.Repeat("x", 65536) + "\xe2"} {
				if _, err := light.Validate(bad); err == nil {
					panic("invalid text prepared")
				}
				if _, err := e.Checked(bad); err == nil {
					panic("invalid text accepted")
				}
				if _, err := e.Tokens(bad); err == nil {
					panic("invalid text accepted by default wrapper")
				}
			}
			for _, text := range []string{"", "🐦", "x\x00y", strings.Repeat("界", 8192)} {
				expected := int(require(e.Tokens(text)))
				if expected != require(e.Checked(text)) || expected != require(e.Reuse(require(light.Validate(text)))) {
					panic("adapter disagreement")
				}
			}
		}
	}
	fmt.Println(len(inputs))
	reader := bufio.NewReader(os.Stdin)
	enc := json.NewEncoder(os.Stdout)
	for {
		var name string
		var reps int
		_, err := fmt.Fscan(reader, &name, &reps)
		if err == io.EOF {
			return
		}
		if err != nil {
			panic(err)
		}
		if name == "verify" {
			verify()
			fmt.Println(true)
			continue
		}
		if name == "allocations" {
			results := make(map[string]float64)
			for k, fn := range ops {
				if !strings.HasSuffix(k, "fast") && !strings.HasSuffix(k, "balanced") {
					continue
				}
				total, j := 0, 0
				results[k] = testing.AllocsPerRun(1024, func() {
					total += fn(inputs[j%len(inputs)])
					j++
				})
				if total == 0 {
					panic("empty allocation check")
				}
			}
			if err := enc.Encode(results); err != nil {
				panic(err)
			}
			continue
		}
		fn := ops[name]
		if fn == nil {
			panic("unknown operation")
		}
		if reps == 0 {
			out := make([]int, len(inputs))
			for j, v := range inputs {
				out[j] = fn(v)
			}
			if err := enc.Encode(out); err != nil {
				panic(err)
			}
			continue
		}
		sum := 0
		start := time.Now()
		for j := 0; j < reps; j++ {
			for _, v := range inputs {
				sum += fn(v)
			}
		}
		elapsed := time.Since(start)
		if sum <= 0 {
			panic("empty result")
		}
		fmt.Println(elapsed.Nanoseconds())
	}
}
