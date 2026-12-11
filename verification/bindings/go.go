package main

import (
	"fmt"
	"os"

	lex "github.com/lexcount/lexcount/bindings/go/v2"
)

func main() {
	counter, err := lex.Open(os.Args[1], os.Args[2], false)
	if err == nil {
		defer counter.Close()
		var result string
		result, err = counter.CountJSON(os.Args[3])
		if err == nil {
			fmt.Print(result)
			return
		}
	}
	fmt.Fprint(os.Stderr, err)
	os.Exit(42)
}
