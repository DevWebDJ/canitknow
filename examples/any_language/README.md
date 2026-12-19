# Not using Python?

CanItKnow only needs to know two things per case: what your system knew, and what the agent received.

1. Run your own code (TypeScript, Go, anything) on a few situations.
2. Save what the agent received as `"sees"` in a JSON file, like [`cases.json`](cases.json).
3. Check the file:

```sh
canitknow check examples/any_language/cases.json
```

The exit code is `0` when the agent can know, `1` when it cannot. That makes it easy to use in CI.
