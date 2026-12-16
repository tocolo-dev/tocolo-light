// Compare the public Go APIs on the same Kimi K2 strings, including cgo and UTF-8 validation.
package main

import (
	"encoding/json"
	"os"
	"time"
	"unicode/utf8"

	"github.com/infinigence/tokenestimate"
	"github.com/zlogic-libs/token-calibrator/go"
	light "tocolo-light"
)

type operation struct {
	name  string
	count func(string) int
}

func read(path string, dest any) {
	data, err := os.ReadFile(path)
	if err != nil {
		panic(err)
	}
	if err = json.Unmarshal(data, dest); err != nil {
		panic(err)
	}
}

func main() {
	var matrices map[string]calibrator.TokenAccumulator
	read(os.Args[1], &matrices)
	const id = "kimi-k2"
	stock := calibrator.NewTokenEstimator(nil, calibrator.TokenEstimatorOptions{})
	trained := calibrator.NewTokenEstimator(matrices, calibrator.TokenEstimatorOptions{})
	base := tokenestimate.NewEstimator()
	sample := base.WithSampling(1000, 500)
	if !trained.Has(id) || base.Name != id || base.EnableSampling {
		panic("incorrect preset")
	}
	ops := []operation{
		{"bytes4", func(t string) int { return (len(t) + 3) / 4 }},
		{"chars4", func(t string) int { return (utf8.RuneCountInString(t) + 3) / 4 }},
		{"estimate", base.Estimate},
		{"sample", sample.Estimate},
		{"stock", func(t string) int { return stock.Estimate(id, t) }},
		{"fit", func(t string) int { return trained.Estimate(id, t) }},
	}
	for i, mode := range []light.Mode{light.Tiny, light.Fast, light.Balanced, light.Full} {
		e, err := light.New("kimi", mode)
		if err != nil {
			panic(err)
		}
		ops = append(ops, operation{[]string{"tiny", "fast", "balanced", "full"}[i], func(s string) int {
			n, err := e.Tokens(s)
			if err != nil {
				panic(err)
			}
			return int(n)
		}})
	}
	output := json.NewEncoder(os.Stdout)
	for _, path := range os.Args[2:] {
		var texts []string
		read(path, &texts)
		counts := map[string][]int{}
		times := map[string][]float64{}
		run := func(fn func(string) int, n int) time.Duration {
			sum := 0
			start := time.Now()
			for range n {
				for _, s := range texts {
					sum += fn(s)
				}
			}
			elapsed := time.Since(start)
			if sum <= 0 {
				panic("empty result")
			}
			return elapsed
		}
		passes := map[string]int{}
		for _, op := range ops {
			for _, s := range texts {
				counts[op.name] = append(counts[op.name], op.count(s))
			}
			n := 1
			for run(op.count, n) < 3*time.Millisecond {
				n *= 2
			}
			run(op.count, n)
			passes[op.name] = n
		}
		for trial := range 11 {
			for i := range ops {
				op := ops[(i+trial)%len(ops)]
				n := passes[op.name]
				times[op.name] = append(times[op.name], float64(run(op.count, n).Nanoseconds())/float64(n*len(texts)))
			}
		}
		if err := output.Encode(map[string]any{"counts": counts, "times": times}); err != nil {
			panic(err)
		}
	}
}
