# Kaggle integration: exact blocker (Weeks 10-12)

The Weeks 10-12 assignment requires successfully connecting to Kaggle and
downloading a real Kaggle dataset (Amazon Fine Food Reviews or Datafiniti
Consumer Reviews of Amazon Products). This was attempted and could not be
completed from this dev sandbox. Exact findings:

1. `pip install kaggle` fails: pypi.org cannot be resolved from this
   sandbox (confirmed via DNS/connection errors, same constraint reported
   in every previous progress report).
2. A direct request to `https://www.kaggle.com` is explicitly rejected by
   this session's own network proxy policy: `HTTP 403 connect_rejected`,
   with the message "this session's network settings don't allow this
   host." This is a stronger, more specific signal than earlier reports'
   "DNS resolution failed" -- it means this exact host is deliberately not
   on this session's allowed list, not merely unreachable.
3. No Kaggle API credentials (`~/.kaggle/kaggle.json`, or
   `KAGGLE_USERNAME`/`KAGGLE_KEY` environment variables) exist in this
   environment, so even if the host were reachable, authenticated API
   calls would fail regardless.

## What would unblock this

- The simplest path: download `Reviews.csv` (Amazon Fine Food Reviews) or
  the Datafiniti CSV manually on a machine with a Kaggle account, then
  attach/upload that file so it can be run through
  `src/preprocessing/kaggle_adapter.py` (`from_kaggle_amazon_fine_food` /
  `from_datafiniti_amazon`), which are implemented and unit-tested against
  synthetic rows shaped like each file's real schema, but have not yet
  been run against the real files themselves.
- Alternatively, on claude.ai, a paid-plan user can allow `kaggle.com`
  under Settings > Capabilities (a Team/Enterprise admin does this under
  Organization settings > Capabilities); on the Free plan only package
  manager domains can be allowed, which would not help here anyway since
  the Kaggle API itself needs credentials regardless of host access.

## What was done instead, honestly disclosed as NOT the same thing

A different real dataset (150 real Telegram Google Play reviews, from the
public `sealuzh/user_quality` GitHub repository) was already integrated in
Weeks 8-9, specifically because `github.com` is reachable from this
sandbox when `kaggle.com` is not. The Weeks 10-12 instructions are explicit
that this does not substitute for the Kaggle requirement, and this
document is that explicit, undisguised acknowledgment: the Kaggle
milestone remains genuinely incomplete, not quietly replaced.
