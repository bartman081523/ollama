package server

// PATCH 2026-07-13: server-side truncation for cloud-passthrough requests.
//
// The local model path runs through `truncateNativeChatMessages` in routes.go,
// which uses the actual llama.cpp tokenizer to drop oldest messages until the
// remaining prompt fits in `opts.NumCtx`. Cloud-passthrough cannot use that
// path (the body is forwarded to Ollama-Cloud verbatim, and we don't have a
// local tokenizer for the cloud model).
//
// Without truncation, the cloud proxy forwards a 22 MB body of 85 base64
// images to Ollama-Cloud, which rejects it with "failed to read request
// body" 400 — breaking Claude-Code sessions at the 16 MB ooni/oohttp limit
// inside the vendored HTTP library.
//
// This file provides a lightweight, JSON-direct truncation that operates on
// the Anthropic `/v1/messages` body and the OpenAI-compatible chat body.
// It estimates tokens as `len(text)/4` plus 768 tokens per image, drops
// oldest non-system messages until the total is under the model's context
// limit, and re-serializes the body with all other fields untouched.

import (
	"encoding/json"
	"log/slog"

	"github.com/ollama/ollama/cmd/launch"
)

// tokensPerImage is the rough token cost of one image in the multimodal
// prompt. Matches routes.go:3091 (the local path uses the same constant).
const tokensPerImage = 768

// charsPerToken is the rough text-to-token ratio. Most English text lands
// in 3.5-4.5 chars/token, and base64-encoded text is even more dense, so 4
// is a conservative lower bound (over-estimate) — we err on the side of
// truncating slightly more aggressively rather than letting an oversized
// body through to the cloud.
const charsPerToken = 4

// messageShape is the small subset of fields we need to inspect a
// message. We don't import the Anthropic types package here because we
// want this code to work for both Anthropic and OpenAI-shaped bodies.
type messageShape struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

// estimateMessageTokens returns a rough token count for a single message.
// Walks the message body looking for `content` (string OR array of
// blocks) and counts chars plus image occurrences.
func estimateMessageTokens(raw json.RawMessage) int {
	var m messageShape
	if err := json.Unmarshal(raw, &m); err != nil {
		// Unknown shape — fall back to raw length.
		return len(raw) / charsPerToken
	}

	var tokens int

	// Try plain string first.
	var s string
	if err := json.Unmarshal(m.Content, &s); err == nil {
		return len(s) / charsPerToken
	}

	// Otherwise try the Anthropic-style block array. We use the block's
	// raw byte length divided by charsPerToken to estimate the cost —
	// that's a closer match to the actual on-the-wire token cost of a
	// base64 image payload than the constant `tokensPerImage` (768) which
	// is calibrated for llama.cpp's vision token budget. Without this,
	// a 22 MB body of 85 base64 images estimates as 85*768 = 65k tokens
	// (well under any 200K+ context limit) and we forward it to
	// Ollama-Cloud, where the 16 MB ooni/oohttp limit kicks in.
	var blocks []json.RawMessage
	if err := json.Unmarshal(m.Content, &blocks); err == nil {
		for _, b := range blocks {
			tokens += estimateBlockTokens(b)
		}
		return tokens
	}

	// Last resort: raw length of the content field.
	return len(m.Content) / charsPerToken
}

// truncateJSONMessages drops oldest non-system messages from `body` until
// the estimated token count is under `maxContextTokens`. Other fields
// (`model`, `max_tokens`, `system`, `tools`, `stream`, ...) are preserved
// as `json.RawMessage` so the wire format stays identical except for the
// truncated `messages` list.
//
// If `maxContextTokens <= 0` or the body has no `messages` array, the body
// is returned unchanged. If even the last message alone exceeds the limit
// (typical: a single user turn packed with 80+ base64 images), the function
// drops oldest images from that message until the message fits, preserving
// text/thinking/tool blocks and the most recent images.
//
// Images are dropped in document order — Claude-Code packs images in the
// order it loaded them, so the oldest get dropped first. This is the right
// policy for our failure mode (OOM at the 16 MB ooni/oohttp limit on
// Ollama-Cloud): keep the most recent context the model needs to continue
// the conversation.
func truncateJSONMessages(body []byte, maxContextTokens int) []byte {
	return truncateJSONMessagesWithModel(body, maxContextTokens, "")
}

// truncateJSONMessagesWithModel is the workhorse behind truncateForCloudModel.
// The modelName is only used for log context (so a single log line tells us
// which cloud model the truncation decision was made for).
func truncateJSONMessagesWithModel(body []byte, maxContextTokens int, modelName string) []byte {
	if maxContextTokens <= 0 {
		return body
	}

	// Decode the document keeping unknown fields raw so we don't lose
	// fields we don't know about (tools, system, etc.).
	var doc map[string]json.RawMessage
	if err := json.Unmarshal(body, &doc); err != nil {
		slog.Debug("cloud truncate: body is not a JSON object, skipping",
			"model", modelName, "body_len", len(body))
		return body
	}

	rawMsgs, ok := doc["messages"]
	if !ok {
		slog.Debug("cloud truncate: no messages field, passing through",
			"model", modelName, "body_len", len(body))
		return body
	}

	// Decode messages as raw JSON values — we re-marshal them verbatim
	// after deciding which ones to keep, so unknown fields on each
	// message are preserved.
	var messages []json.RawMessage
	if err := json.Unmarshal(rawMsgs, &messages); err != nil {
		slog.Debug("cloud truncate: messages is not an array, passing through",
			"model", modelName, "body_len", len(body))
		return body
	}
	if len(messages) == 0 {
		slog.Debug("cloud truncate: empty messages array, passing through",
			"model", modelName, "body_len", len(body))
		return body
	}

	// Per-message token estimate. Also count image blocks across all
	// messages so the summary log can show "X images total".
	estimate := make([]int, len(messages))
	total := 0
	totalImages := 0
	for i, m := range messages {
		estimate[i] = estimateMessageTokens(m)
		total += estimate[i]
		totalImages += countImageBlocks(m)
	}

	slog.Debug("cloud truncate: pre-truncation stats",
		"model", modelName,
		"body_len", len(body),
		"messages", len(messages),
		"images", totalImages,
		"estimated_tokens", total,
		"max_context_tokens", maxContextTokens)

	if total <= maxContextTokens {
		// Body fits — pass through. The summary line is still useful
		// because it confirms we evaluated the body and decided it
		// didn't need truncation. Same field set as the truncation
		// path so a log-grep on "cloud passthrough body stats" sees
		// a consistent shape regardless of outcome.
		slog.Info("cloud passthrough body stats",
			"model", modelName,
			"body_len_in", len(body),
			"body_len_out", len(body),
			"truncated", false,
			"messages_in", len(messages),
			"messages_out", len(messages),
			"messages_dropped", 0,
			"images_in", totalImages,
			"images_out", totalImages,
			"images_dropped", 0,
			"estimated_tokens_in", total,
			"max_context_tokens", maxContextTokens,
			"strategy", "none")
		return body
	}

	// Find the longest suffix of messages that fits at the message
	// level. We want the LARGEST startIdx such that
	// sum(estimate[i] for i in [startIdx, lastIdx]) <= maxContextTokens.
	// Walk startIdx from 0 upward; the first one whose suffix fits is
	// the longest such suffix. If even startIdx=lastIdx (just the last
	// message) doesn't fit, bestStart stays at lastIdx — the inner
	// shrinkMessageImages pass below will trim that message itself.
	lastIdx := len(messages) - 1
	bestStart := lastIdx
	for startIdx := 0; startIdx <= lastIdx; startIdx++ {
		sum := 0
		for i := startIdx; i <= lastIdx; i++ {
			sum += estimate[i]
		}
		if sum <= maxContextTokens {
			bestStart = startIdx
			break
		}
	}

	// Re-collect any system messages that appeared before bestStart so we
	// don't lose them.
	var keptSystem []json.RawMessage
	for i := 0; i < bestStart; i++ {
		var m messageShape
		if json.Unmarshal(messages[i], &m) == nil && m.Role == "system" {
			keptSystem = append(keptSystem, messages[i])
		}
	}

	kept := append(keptSystem, messages[bestStart:]...)

	// If the kept slice contains a single message that is still too big,
	// shrink that message by dropping oldest image blocks until it fits.
	// (With keptSystem empty, kept is exactly the trailing suffix.)
	// Iterate from the end backwards — most recent image is most valuable.
	if len(kept) > 0 {
		lastMsg := kept[len(kept)-1]
		var m messageShape
		if json.Unmarshal(lastMsg, &m) == nil {
			otherTotal := 0
			for i := 0; i < len(kept)-1; i++ {
				otherTotal += estimateMessageTokens(kept[i])
			}
			budget := maxContextTokens - otherTotal
			if budget < 0 {
				budget = 0
			}
			if shrunk, ok := shrinkMessageImages(lastMsg, budget); ok {
				kept[len(kept)-1] = shrunk
			}
		}
	}

	dropped := len(messages) - len(kept)
	imagesDropped := 0
	if len(kept) > 0 {
		// Locate the last non-system message in `kept` — that's the one
		// that may have been shrunk by shrinkMessageImages above. Compare
		// its image count to the original last message to derive the
		// number of images we actually dropped.
		originalLast := messages[len(messages)-1]
		shrunkLast := kept[len(kept)-1]
		// If we prepended keptSystem messages, the last user message in
		// `kept` is at kept[len(keptSystem)] (assuming keptSystem is a
		// prefix of kept).
		if len(keptSystem) > 0 && len(kept) > len(keptSystem) {
			shrunkLast = kept[len(keptSystem)]
		}
		imagesDropped = countImageBlocks(originalLast) - countImageBlocks(shrunkLast)
		if imagesDropped < 0 {
			// Shouldn't happen, but guard against negative counts if
			// the message shape shifted unexpectedly.
			imagesDropped = 0
		}
	}
	// Final summary: a single slog.Info line per request that tells us
	// everything we need to know about the truncation decision. Format
	// chosen so a log-grep on "cloud passthrough body stats" finds every
	// request — both passed-through and truncated.
	out, err := json.Marshal(kept)
	if err != nil {
		return body
	}
	doc["messages"] = out
	outBody, err := json.Marshal(doc)
	if err != nil {
		return body
	}

	slog.Info("cloud passthrough body stats",
		"model", modelName,
		"body_len_in", len(body),
		"body_len_out", len(outBody),
		"truncated", dropped > 0 || imagesDropped > 0,
		"messages_in", len(messages),
		"messages_out", len(kept),
		"messages_dropped", dropped,
		"images_in", totalImages,
		"images_out", totalImages-imagesDropped,
		"images_dropped", imagesDropped,
		"estimated_tokens_in", total,
		"max_context_tokens", maxContextTokens,
		"strategy", truncateStrategy(dropped, imagesDropped))

	return outBody
}

// truncateStrategy returns a short tag describing which truncation
// strategy was applied, for log clarity:
//
//	"none"     — body fit, no truncation
//	"messages" — only whole messages were dropped
//	"images"   — only images within the last message were dropped
//	"both"     — both messages and images were dropped
func truncateStrategy(messagesDropped, imagesDropped int) string {
	switch {
	case messagesDropped == 0 && imagesDropped == 0:
		return "none"
	case messagesDropped > 0 && imagesDropped > 0:
		return "both"
	case messagesDropped > 0:
		return "messages"
	default:
		return "images"
	}
}

// shrinkMessageImages returns a copy of `rawMsg` with oldest image blocks
// dropped from the content array (Anthropic-style or OpenAI-style) until
// the resulting message fits in `budgetTokens`. The second return value is
// false if the message shape is unrecognized or the budget is already
// exhausted by non-image content (in which case the caller should accept
// the message as-is and let the cloud reject it).
//
// The content array is mutated in place and re-marshaled; all non-image
// blocks (text, thinking, tool_use, tool_result, ...) are preserved.
func shrinkMessageImages(rawMsg json.RawMessage, budgetTokens int) (json.RawMessage, bool) {
	if budgetTokens <= 0 {
		return rawMsg, false
	}

	var m messageShape
	if err := json.Unmarshal(rawMsg, &m); err != nil {
		return rawMsg, false
	}

	// Try to parse content as an array of blocks. If it's a string,
	// there's nothing to shrink.
	var rawBlocks []json.RawMessage
	if err := json.Unmarshal(m.Content, &rawBlocks); err != nil {
		return rawMsg, false
	}

	// Compute the per-block token cost and identify image blocks.
	type blockInfo struct {
		raw       json.RawMessage
		tokens    int
		isImage   bool
		blockType string
	}
	blocks := make([]blockInfo, 0, len(rawBlocks))
	nonImageTokens := 0
	for _, b := range rawBlocks {
		var probe struct {
			Type string `json:"type"`
		}
		_ = json.Unmarshal(b, &probe)
		isImage := probe.Type == "image" || probe.Type == "image_url"
		tokens := estimateBlockTokens(b)
		blocks = append(blocks, blockInfo{raw: b, tokens: tokens, isImage: isImage, blockType: probe.Type})
		if !isImage {
			nonImageTokens += tokens
		}
	}

	if nonImageTokens >= budgetTokens {
		// No room for any image; let the caller decide.
		return rawMsg, false
	}

	imageBudget := budgetTokens - nonImageTokens

	// Walk images in document order, keeping the most recent ones. We
	// compute the suffix of image blocks whose total fits, then drop
	// everything before that suffix.
	type imgPos struct {
		idx    int // index into blocks
		tokens int
	}
	imgs := make([]imgPos, 0)
	for i, b := range blocks {
		if b.isImage {
			imgs = append(imgs, imgPos{idx: i, tokens: b.tokens})
		}
	}
	if len(imgs) == 0 {
		return rawMsg, false
	}

	// Find the longest suffix of imgs whose sum fits in imageBudget.
	// Walk start from 0 (longest possible suffix = all images) upward;
	// the first start whose sum fits is the answer. If even start=len-1
	// (just the last image) doesn't fit, no image fits and we drop
	// them all by keeping the suffix empty.
	bestImgStart := len(imgs)
	for start := 0; start < len(imgs); start++ {
		sum := 0
		for j := start; j < len(imgs); j++ {
			sum += imgs[j].tokens
		}
		if sum <= imageBudget {
			bestImgStart = start
			break
		}
	}

	// Indices into blocks to keep. We keep all non-image blocks, plus the
	// image blocks from imgs[bestImgStart:] onward.
	keptImgIdx := make(map[int]struct{}, len(imgs)-bestImgStart)
	for _, p := range imgs[bestImgStart:] {
		keptImgIdx[p.idx] = struct{}{}
	}

	// If keeping everything, no shrink needed.
	imagesDropped := len(imgs) - (len(imgs) - bestImgStart)
	if imagesDropped == 0 {
		return rawMsg, false
	}

	keptBlocks := make([]json.RawMessage, 0, len(blocks))
	for i, b := range blocks {
		if b.isImage {
			if _, keep := keptImgIdx[i]; !keep {
				continue
			}
		}
		keptBlocks = append(keptBlocks, b.raw)
	}

	newContent, err := json.Marshal(keptBlocks)
	if err != nil {
		return rawMsg, false
	}

	// Reassemble the message with the new content. We need to preserve
	// every other field of the original message; easiest path is to
	// re-marshal from a generic map.
	var generic map[string]json.RawMessage
	if err := json.Unmarshal(rawMsg, &generic); err != nil {
		return rawMsg, false
	}
	generic["content"] = newContent
	out, err := json.Marshal(generic)
	if err != nil {
		return rawMsg, false
	}
	return out, true
}

// countImageBlocks returns the number of image-type blocks in a message's
// content array (or 0 if the shape is unrecognized / not an array).
func countImageBlocks(rawMsg json.RawMessage) int {
	var m messageShape
	if json.Unmarshal(rawMsg, &m) != nil {
		return 0
	}
	var rawBlocks []json.RawMessage
	if json.Unmarshal(m.Content, &rawBlocks) != nil {
		return 0
	}
	n := 0
	for _, b := range rawBlocks {
		var probe struct {
			Type string `json:"type"`
		}
		_ = json.Unmarshal(b, &probe)
		if probe.Type == "image" || probe.Type == "image_url" {
			n++
		}
	}
	return n
}

// estimateBlockTokens is like estimateMessageTokens but for a single
// content block. Used by shrinkMessageImages to price each block
// individually so we can decide which images to keep.
func estimateBlockTokens(raw json.RawMessage) int {
	var probe struct {
		Type string          `json:"type"`
		Text string          `json:"text"`
		URL  json.RawMessage `json:"url"`
	}
	if err := json.Unmarshal(raw, &probe); err != nil {
		return len(raw) / charsPerToken
	}
	switch probe.Type {
	case "image":
		// Anthropic image block: {type, source: {type: "base64", media_type, data}}
		// The "data" is the largest field. Fall through to length-based estimate.
		return len(raw) / charsPerToken
	case "image_url":
		// OpenAI image_url block: {type, image_url: {url, detail}}. The URL
		// field carries the base64 payload. Estimate from its length.
		if len(probe.URL) > 0 {
			// Strip the data:...;base64, prefix and the JSON quoting
			// before dividing. Raw length is a safe upper bound.
			return len(probe.URL) / charsPerToken
		}
		return tokensPerImage
	}
	if probe.Text != "" {
		return len(probe.Text) / charsPerToken
	}
	return len(raw) / charsPerToken
}

// truncateForCloudModel is the convenience wrapper used by
// cloudPassthroughMiddleware: looks up the model's context limit and
// truncates the body if needed. A return value equal to the input means
// no truncation was necessary.
//
// If the model isn't in the limit table, we still log a single Info line
// so we can see which cloud models are being hit without protection — a
// useful signal for "we should add this model to extraCloudModelLimits".
func truncateForCloudModel(body []byte, modelName string) []byte {
	limit, ok := launch.LookupCloudModelLimitForProxy(modelName)
	if !ok || limit.Context <= 0 {
		slog.Info("cloud passthrough body stats",
			"model", modelName,
			"body_len_in", len(body),
			"body_len_out", len(body),
			"truncated", false,
			"messages_in", -1, // -1 = unknown (no limit table entry)
			"max_context_tokens", 0,
			"strategy", "no_limit",
			"note", "model not in extraCloudModelLimits — body forwarded verbatim")
		return body
	}
	return truncateJSONMessagesWithModel(body, limit.Context, modelName)
}
