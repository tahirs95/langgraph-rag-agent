# Public API

## Authentication

The API uses personal access tokens. Create a token in Settings, then Developer. Tokens can be read-only or read-write, and they expire after 90 days unless you choose a shorter period.

## Rate limits

Each token can make 120 requests per minute. When the limit is exceeded the API returns HTTP 429 with a Retry-After header that says how many seconds to wait.

## Webhooks

Webhooks send an HTTP POST to your URL when a note is created, updated or deleted. Each request is signed with an HMAC-SHA256 signature in the X-Quillpad-Signature header. Failed deliveries are retried up to 5 times with exponential backoff.
