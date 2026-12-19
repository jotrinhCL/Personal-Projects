# 🧋 RariTea

A rare-answer word game about Asian communities in the Bay Area and Southern California. Get the most tea in the cup by naming something other players overlook.

## Play locally

Use Node.js 22.13 or newer. Node.js 24 is recommended. From the RariTea directory, run the following commands.

```sh
npm test
npm start
```

Open [localhost:3000](http://localhost:3000). The app has no npm dependencies. The server listens on all interfaces by default. Set `HOST=127.0.0.1` to limit it to this machine, or change `PORT` to use a different port.

## One game

Daily uses a shared seed that changes at 7 a.m. Pacific, including daylight saving changes. Unlimited picks a new seed each game. Each ten-prompt draw has two Bay Area prompts, two SoCal prompts, two prompts shared by both communities, two ABG culture prompts, one China prompt and one Chinese international student life prompt.

Type one answer within 25 seconds. You can retry unrecognized guesses while time remains. A suggested spelling is only submitted when you select it. The timer stops at the reveal. A pass or timeout scores zero.

| Tier | Points | Cup fill |
|---|---:|---:|
| Common | 10 | 10% |
| Uncommon | 25 | 25% |
| Rare | 50 | 50% |
| Epic | 75 | 75% |
| Legendary | 100 | 100% |

## Scoring and storage

The answer bank sets the initial rarity of each answer. The game adjusts it using the relative popularity of that answer among accepted guesses on this server. The current round uses a snapshot of counts from before the guess. The displayed match counts are actual submissions. They can include repeat players. The server has no accounts or competitive leaderboard.

Daily progress, sound preferences and personal stats use browser storage. Reopening an active prompt keeps its original deadline. The server stores aggregate counts per prompt and canonical answer in the ignored file `data/votes.sqlite`. Misses and raw text never go to the server. Keep this directory on persistent storage when hosting. Different installations have separate counts.

## Question bank

Edit `public/bank.js`. Each call to `add` defines a group, stable ID, prompt, hint and five comma-separated answer rows in ascending rarity. Put alternate spellings after the canonical name, separated by a pipe character. For example, `Molly Tea|茉莉奶白|molinaibai` gives one score to all three forms. The game normalizes case, spaces, punctuation and accents, but the list is finite. Add newly verified answers and aliases to improve coverage.

Keep a prompt's ID and answer names stable when adding aliases. Assign a new ID for a different question so prior counts stay separate. Keep international student questions at 10% of the full bank. Run `npm test` before publishing changes. A fresh page load picks up the updated bank, and the server revalidates its list when the file changes. A separate scheduled task maintains the game branch. Running a local copy does not install the task.

The tests check the mix over 1,000 seeds, aliases, closed category sizes, scoring, the Pacific cutoff, and the HTTP API against an in-memory database.

## Artwork and fonts

The San Francisco scene was generated for this game. The lettering, icons and boba cup are SVG pixel art in `public/art.js`. The cup uses CSS animations and respects reduced motion settings. Jersey 10 and Press Start 2P are bundled with their SIL Open Font Licenses in `public/assets`.
