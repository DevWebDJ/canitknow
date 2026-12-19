# Contributing

The most useful thing you can add is **a real case**: two situations that reached an agent as the same input but needed different decisions.

## Share a case without writing code

[Open a "Share a failure case" issue](https://github.com/DevWebDJ/canitknow/issues/new?template=failure-case.yml). Four short fields. Use made-up data.

## Add a case as a file

1. Copy [`src/canitknow/cases/lookup.json`](src/canitknow/cases/lookup.json) to a new file in the same folder.
2. Fill it in:

   | Key | What to write |
   |---|---|
   | `title` | The mix-up as a short question. |
   | `question` | The task the agent was given. |
   | `about` | Three or four plain sentences: what happens, and what gets lost. |
   | `inspired_by` | Link to a public issue, if there is one. |
   | `cases` | Each case has a `name`, a `situation` (flat fields) and the right `decision`. |
   | `pipeline` | The steps the data goes through. Each step has a `name` and either `keep` or `drop` with a list of fields. |

3. Keep everything the same between the cases except the one thing that matters. Same IDs, same dates.
4. Use made-up data. No real names, customers, IDs or secrets.
5. Run:

   ```sh
   python scripts/build_demo.py     # puts your case into the demo page
   python -m pytest
   canitknow demo your-file-name
   ```

The tests check that every shipped case shows a real mix-up and explains itself.

## Change the code

```sh
python -m pip install -e ".[dev]"
python -m pytest
```

- Zero dependencies in the package. Please keep it that way.
- Every message a user can see should make sense to someone reading it for the first time. Short sentences, plain words.
- Add a test for what you change.
