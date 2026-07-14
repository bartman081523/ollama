package server

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/klauspost/compress/zstd"
)

func TestCopyProxyRequestHeaders_StripsConnectionTokenHeaders(t *testing.T) {
	src := http.Header{}
	src.Add("Connection", "keep-alive, X-Trace-Hop, x-alt-hop")
	src.Add("X-Trace-Hop", "drop-me")
	src.Add("X-Alt-Hop", "drop-me-too")
	src.Add("Keep-Alive", "timeout=5")
	src.Add("X-End-To-End", "keep-me")

	dst := http.Header{}
	copyProxyRequestHeaders(dst, src)

	if got := dst.Get("Connection"); got != "" {
		t.Fatalf("expected Connection to be stripped, got %q", got)
	}
	if got := dst.Get("Keep-Alive"); got != "" {
		t.Fatalf("expected Keep-Alive to be stripped, got %q", got)
	}
	if got := dst.Get("X-Trace-Hop"); got != "" {
		t.Fatalf("expected X-Trace-Hop to be stripped via Connection token, got %q", got)
	}
	if got := dst.Get("X-Alt-Hop"); got != "" {
		t.Fatalf("expected X-Alt-Hop to be stripped via Connection token, got %q", got)
	}
	if got := dst.Get("X-End-To-End"); got != "keep-me" {
		t.Fatalf("expected X-End-To-End to be forwarded, got %q", got)
	}
}

func TestCopyProxyResponseHeaders_StripsConnectionTokenHeaders(t *testing.T) {
	src := http.Header{}
	src.Add("Connection", "X-Upstream-Hop")
	src.Add("X-Upstream-Hop", "drop-me")
	src.Add("Content-Type", "application/json")
	src.Add("X-Server-Trace", "keep-me")

	dst := http.Header{}
	copyProxyResponseHeaders(dst, src)

	if got := dst.Get("Connection"); got != "" {
		t.Fatalf("expected Connection to be stripped, got %q", got)
	}
	if got := dst.Get("X-Upstream-Hop"); got != "" {
		t.Fatalf("expected X-Upstream-Hop to be stripped via Connection token, got %q", got)
	}
	if got := dst.Get("Content-Type"); got != "application/json" {
		t.Fatalf("expected Content-Type to be forwarded, got %q", got)
	}
	if got := dst.Get("X-Server-Trace"); got != "keep-me" {
		t.Fatalf("expected X-Server-Trace to be forwarded, got %q", got)
	}
}

func TestResolveCloudProxyBaseURL_Default(t *testing.T) {
	baseURL, signingHost, overridden, err := resolveCloudProxyBaseURL("", gin.ReleaseMode)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if overridden {
		t.Fatal("expected override=false for empty input")
	}
	if baseURL != defaultCloudProxyBaseURL {
		t.Fatalf("expected default base URL %q, got %q", defaultCloudProxyBaseURL, baseURL)
	}
	if signingHost != defaultCloudProxySigningHost {
		t.Fatalf("expected default signing host %q, got %q", defaultCloudProxySigningHost, signingHost)
	}
}

func TestResolveCloudProxyBaseURL_ReleaseAllowsLoopback(t *testing.T) {
	baseURL, signingHost, overridden, err := resolveCloudProxyBaseURL("http://localhost:8080", gin.ReleaseMode)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !overridden {
		t.Fatal("expected override=true")
	}
	if baseURL != "http://localhost:8080" {
		t.Fatalf("unexpected base URL: %q", baseURL)
	}
	if signingHost != "localhost" {
		t.Fatalf("unexpected signing host: %q", signingHost)
	}
}

func TestResolveCloudProxyBaseURL_ReleaseRejectsNonLoopback(t *testing.T) {
	_, _, _, err := resolveCloudProxyBaseURL("https://example.com", gin.ReleaseMode)
	if err == nil {
		t.Fatal("expected error for non-loopback override in release mode")
	}
}

func TestResolveCloudProxyBaseURL_DevAllowsNonLoopbackHTTPS(t *testing.T) {
	baseURL, signingHost, overridden, err := resolveCloudProxyBaseURL("https://example.com:8443", gin.DebugMode)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !overridden {
		t.Fatal("expected override=true")
	}
	if baseURL != "https://example.com:8443" {
		t.Fatalf("unexpected base URL: %q", baseURL)
	}
	if signingHost != "example.com" {
		t.Fatalf("unexpected signing host: %q", signingHost)
	}
}

func TestResolveCloudProxyBaseURL_DevRejectsNonLoopbackHTTP(t *testing.T) {
	_, _, _, err := resolveCloudProxyBaseURL("http://example.com", gin.DebugMode)
	if err == nil {
		t.Fatal("expected error for non-loopback http override in dev mode")
	}
}

func TestBuildCloudSignatureChallengeIncludesExistingQuery(t *testing.T) {
	req, err := http.NewRequest(http.MethodPost, "https://ollama.com/v1/messages?beta=true&foo=bar", nil)
	if err != nil {
		t.Fatalf("failed to create request: %v", err)
	}

	got := buildCloudSignatureChallenge(req, "123")
	want := "POST,/v1/messages?beta=true&foo=bar&ts=123"
	if got != want {
		t.Fatalf("challenge mismatch: got %q want %q", got, want)
	}
	if req.URL.RawQuery != "beta=true&foo=bar&ts=123" {
		t.Fatalf("unexpected signed query: %q", req.URL.RawQuery)
	}
}

func TestCloudPassthroughMiddleware_ZstdBody(t *testing.T) {
	gin.SetMode(gin.TestMode)

	plainBody := []byte(`{"model":"test-model:cloud","messages":[{"role":"user","content":"hi"}]}`)
	var compressed bytes.Buffer
	w, err := zstd.NewWriter(&compressed)
	if err != nil {
		t.Fatalf("zstd writer: %v", err)
	}
	if _, err := w.Write(plainBody); err != nil {
		t.Fatalf("zstd write: %v", err)
	}
	if err := w.Close(); err != nil {
		t.Fatalf("zstd close: %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader(compressed.Bytes()))
	req.Header.Set("Content-Encoding", "zstd")
	rec := httptest.NewRecorder()

	// Track whether the middleware detected the cloud model by checking
	// if c.Next() was called (non-cloud path) vs c.Abort() (cloud path).
	nextCalled := false

	r := gin.New()
	r.POST("/v1/responses", cloudPassthroughMiddleware("test"), func(c *gin.Context) {
		nextCalled = true
		// Verify the body is decompressed and Content-Encoding is removed.
		body, err := io.ReadAll(c.Request.Body)
		if err != nil {
			t.Fatalf("read body: %v", err)
		}
		model, ok := extractModelField(body)
		if !ok {
			t.Fatal("expected to extract model from decompressed body")
		}
		if model != "test-model:cloud" {
			t.Fatalf("expected model %q, got %q", "test-model:cloud", model)
		}
		if enc := c.GetHeader("Content-Encoding"); enc != "" {
			t.Fatalf("expected Content-Encoding to be removed, got %q", enc)
		}
		c.Status(http.StatusOK)
	})
	r.ServeHTTP(rec, req)

	// The cloud passthrough middleware should detect the cloud model and
	// proxy (abort), so the next handler should NOT be called.
	// However, since there's no actual cloud server to proxy to, the
	// middleware will attempt to proxy and fail. We just verify it didn't
	// fall through to c.Next() due to failure to read the compressed body.
	if nextCalled {
		t.Fatal("expected cloud passthrough to detect cloud model from zstd body, but it fell through to next handler")
	}
}

func TestCloudPassthroughMiddleware_ZstdBodyTooLarge(t *testing.T) {
	gin.SetMode(gin.TestMode)

	// Create a body that exceeds the 20MB limit
	oversized := make([]byte, maxDecompressedBodySize+1024)
	for i := range oversized {
		oversized[i] = 'A'
	}

	var compressed bytes.Buffer
	w, err := zstd.NewWriter(&compressed)
	if err != nil {
		t.Fatalf("zstd writer: %v", err)
	}
	if _, err := w.Write(oversized); err != nil {
		t.Fatalf("zstd write: %v", err)
	}
	if err := w.Close(); err != nil {
		t.Fatalf("zstd close: %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader(compressed.Bytes()))
	req.Header.Set("Content-Encoding", "zstd")
	rec := httptest.NewRecorder()

	r := gin.New()
	r.POST("/v1/responses", cloudPassthroughMiddleware("test"), func(c *gin.Context) {
		t.Fatal("handler should not be reached for oversized body")
	})
	r.ServeHTTP(rec, req)

	if rec.Code != http.StatusBadRequest {
		t.Fatalf("expected status 400, got %d", rec.Code)
	}
}

func TestBuildCloudSignatureChallengeOverwritesExistingTimestamp(t *testing.T) {
	req, err := http.NewRequest(http.MethodPost, "https://ollama.com/v1/messages?beta=true&ts=999", nil)
	if err != nil {
		t.Fatalf("failed to create request: %v", err)
	}

	got := buildCloudSignatureChallenge(req, "123")
	want := "POST,/v1/messages?beta=true&ts=123"
	if got != want {
		t.Fatalf("challenge mismatch: got %q want %q", got, want)
	}
	if req.URL.RawQuery != "beta=true&ts=123" {
		t.Fatalf("unexpected signed query: %q", req.URL.RawQuery)
	}
}

func TestJSONLFramingResponseWriter_SplitsCoalescedLines(t *testing.T) {
	rec := &chunkRecorder{header: http.Header{}}
	w := &jsonlFramingResponseWriter{ResponseWriter: rec}

	payload := []byte("{\"a\":1}\n{\"b\":2}\n")
	if n, err := w.Write(payload); err != nil {
		t.Fatalf("write failed: %v", err)
	} else if n != len(payload) {
		t.Fatalf("write byte count mismatch: got %d want %d", n, len(payload))
	}

	if err := w.FlushPending(); err != nil {
		t.Fatalf("FlushPending failed: %v", err)
	}

	if len(rec.chunks) != 2 {
		t.Fatalf("expected 2 framed writes, got %d", len(rec.chunks))
	}
	if got := string(rec.chunks[0]); got != `{"a":1}` {
		t.Fatalf("first chunk mismatch: got %q", got)
	}
	if got := string(rec.chunks[1]); got != `{"b":2}` {
		t.Fatalf("second chunk mismatch: got %q", got)
	}
}

func TestJSONLFramingResponseWriter_FlushPendingWritesTrailingLine(t *testing.T) {
	rec := &chunkRecorder{header: http.Header{}}
	w := &jsonlFramingResponseWriter{ResponseWriter: rec}

	if _, err := w.Write([]byte("{\"a\":1")); err != nil {
		t.Fatalf("write failed: %v", err)
	}
	if len(rec.chunks) != 0 {
		t.Fatalf("expected no writes before newline/flush, got %d", len(rec.chunks))
	}

	if err := w.FlushPending(); err != nil {
		t.Fatalf("FlushPending failed: %v", err)
	}
	if len(rec.chunks) != 1 {
		t.Fatalf("expected 1 write after FlushPending, got %d", len(rec.chunks))
	}
	if got := string(rec.chunks[0]); got != `{"a":1` {
		t.Fatalf("trailing chunk mismatch: got %q", got)
	}
}

type chunkRecorder struct {
	header http.Header
	status int
	chunks [][]byte
}

func (r *chunkRecorder) Header() http.Header {
	return r.header
}

func (r *chunkRecorder) WriteHeader(statusCode int) {
	r.status = statusCode
}

func (r *chunkRecorder) Write(p []byte) (int, error) {
	cp := append([]byte(nil), p...)
	r.chunks = append(r.chunks, cp)
	return len(p), nil
}

// --- Tests reproducing the b574cc90-session failure pattern ---
// These tests exercise the cloudPassthroughMiddleware with a body that
// mirrors the Claude-Code session that hits "API Error: 400 failed to read
// request body" mid-conversation. The pattern: 80+ images as base64
// accumulated in the message history, pushing the JSON body past the limit.

// makeAnthropicImageMessage builds a single Anthropic-format message
// containing `nImages` base64-encoded PNG images of `imageBytes` each.
func makeAnthropicImageMessage(nImages, imageBytes int) map[string]any {
	imgData := make([]byte, imageBytes)
	for i := range imgData {
		imgData[i] = 0xFF
	}
	encoded := base64.StdEncoding.EncodeToString(imgData)

	blocks := make([]map[string]any, 0, nImages)
	for i := 0; i < nImages; i++ {
		blocks = append(blocks, map[string]any{
			"type": "image",
			"source": map[string]any{
				"type":       "base64",
				"media_type": "image/png",
				"data":       encoded,
			},
		})
	}
	return map[string]any{"role": "user", "content": blocks}
}

// TestCloudPassthroughMiddleware_ManyBase64Images_NoBodyLimit
// Reproduces the b574cc90 pattern: 85 base64 images. Verifies that the
// middleware does NOT impose a body-size limit on uncompressed requests
// (it should only limit zstd-compressed bodies via maxDecompressedBodySize).
func TestCloudPassthroughMiddleware_ManyBase64Images_NoBodyLimit(t *testing.T) {
	gin.SetMode(gin.TestMode)

	cases := []struct {
		name      string
		nImages   int
		imageKiB  int
	}{
		{"85 images of 200KiB", 85, 200},
		{"100 images of 250KiB", 100, 250},
		{"50 images of 500KiB", 50, 500},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			msg := makeAnthropicImageMessage(tc.nImages, tc.imageKiB*1024)
			payload := map[string]any{
				"model":     "minimax-m3:cloud",
				"max_tokens": 10,
				"messages":  []any{msg},
			}
			body, err := json.Marshal(payload)
			if err != nil {
				t.Fatalf("marshal: %v", err)
			}
			t.Logf("payload body size: %d bytes (%.2f MiB)", len(body), float64(len(body))/(1<<20))

			// Install a stub upstream so the middleware tries to forward the
			// (correctly parsed) body. We do NOT call out to the real cloud;
			// we just want to confirm whether the body passes parsing.
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(`{"id":"msg_test","type":"message","role":"assistant","content":[]}`))
			}))
			defer upstream.Close()
			cloudProxyBaseURL = upstream.URL
			t.Cleanup(func() { cloudProxyBaseURL = defaultCloudProxyBaseURL })

			req := httptest.NewRequest(http.MethodPost, "/v1/messages?beta=true", bytes.NewReader(body))
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set("x-api-key", "ollama")
			req.Header.Set("anthropic-version", "2023-06-01")
			rec := httptest.NewRecorder()

			r := gin.New()
			r.POST("/v1/messages", cloudPassthroughMiddleware(cloudErrRemoteInferenceUnavailable), func(c *gin.Context) {
				t.Fatal("handler should not be reached for cloud-passthrough")
			})
			r.ServeHTTP(rec, req)

			// We expect either 200 (upstream OK) or a 5xx from the stub if
			// something else fails. The FAILURE we're looking for is a
			// "failed to read request body" 400 — that would mean the
			// middleware short-circuited on a body-size limit.
			respBody := rec.Body.String()
			if rec.Code == http.StatusBadRequest && strings.Contains(respBody, "failed to read request body") {
				t.Fatalf("got the b574cc90 failure pattern: HTTP 400, body=%q", respBody)
			}
			t.Logf("got HTTP %d (body preview: %.120s)", rec.Code, respBody)
		})
	}
}

// TestCloudPassthroughMiddleware_B574cc90ExactPattern is the canonical
// regression test for the body-limit problem: 85 images of 200 KiB in a
// single user message, matching the b574cc90 session that broke.
//
// PATCH 2026-07-13 (round 2): with the new server-side truncation
// (estimateBlockTokens uses len(raw)/charsPerToken to capture the
// actual base64 byte cost, plus shrinkMessageImages drops oldest image
// blocks from an oversized single message), the upstream must receive
// a truncated body that fits within the minimax-m3:cloud context limit
// (524288 tokens). 85 images × ~50,000 estimated tokens each = ~4.2M
// tokens, which must be cut down to ≤524288 by dropping oldest images.
func TestCloudPassthroughMiddleware_B574cc90ExactPattern(t *testing.T) {
	gin.SetMode(gin.TestMode)

	msg := makeAnthropicImageMessage(85, 200*1024)
	payload := map[string]any{
		"model":      "minimax-m3:cloud",
		"max_tokens": 10,
		"messages":   []any{msg},
	}
	body, err := json.Marshal(payload)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintf(w, `{"upstream_received_bytes":%d}`, r.ContentLength)
	}))
	defer upstream.Close()
	cloudProxyBaseURL = upstream.URL
	t.Cleanup(func() { cloudProxyBaseURL = defaultCloudProxyBaseURL })

	req := httptest.NewRequest(http.MethodPost, "/v1/messages?beta=true", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", "ollama")
	req.Header.Set("anthropic-version", "2023-06-01")
	rec := httptest.NewRecorder()

	r := gin.New()
	r.POST("/v1/messages", cloudPassthroughMiddleware(cloudErrRemoteInferenceUnavailable), func(c *gin.Context) {
		t.Fatal("handler should not be reached for cloud-passthrough")
	})
	r.ServeHTTP(rec, req)

	respBody := rec.Body.String()
	if rec.Code == http.StatusBadRequest && strings.Contains(respBody, "failed to read request body") {
		t.Fatalf("b574cc90 pattern reproduced: HTTP 400, body=%q", respBody)
	}
	if rec.Code != http.StatusOK {
		t.Fatalf("expected upstream 200, got HTTP %d: %s", rec.Code, respBody)
	}
	// The b574cc90 payload is ~22 MB but the minimax-m3 524K token
	// context can only hold ~10 images at 200 KiB each, so the body
	// MUST be truncated — the upstream must receive strictly fewer
	// bytes than the original.
	var upstreamInfo struct {
		UpstreamReceivedBytes int `json:"upstream_received_bytes"`
	}
	if err := json.Unmarshal([]byte(respBody), &upstreamInfo); err != nil {
		t.Fatalf("upstream response is not valid JSON: %v: %s", err, respBody)
	}
	if upstreamInfo.UpstreamReceivedBytes >= len(body) {
		t.Fatalf("expected upstream to receive truncated body, got %d bytes (orig %d)",
			upstreamInfo.UpstreamReceivedBytes, len(body))
	}
	t.Logf("truncated b574cc90 from %d bytes to %d bytes (%.1f%% reduction)",
		len(body), upstreamInfo.UpstreamReceivedBytes,
		100*float64(len(body)-upstreamInfo.UpstreamReceivedBytes)/float64(len(body)))
}

// TestCloudPassthroughMiddleware_TruncatesOversizedForCloud exercises the
// server-side truncation safeguard: a body whose estimated token count
// exceeds the model's context limit must be truncated before being
// forwarded to the cloud.
//
// PATCH 2026-07-13 (round 2): estimateBlockTokens uses len(raw)/charsPerToken
// to capture actual base64 byte cost, so we use 1 KiB images (≈ 250
// tokens/image under the new estimate) and send 2500 of them in a single
// user message — ~625,000 estimated tokens, above the 524,288 limit. The
// function should drop oldest images from the single message until the
// message fits.
func TestCloudPassthroughMiddleware_TruncatesOversizedForCloud(t *testing.T) {
	gin.SetMode(gin.TestMode)

	// One user message with 2500 base64 images of 1 KiB each. With the
	// new per-byte estimate, that's ~625K tokens — above the 524,288
	// limit. The function should keep the most recent images and drop
	// the older ones, preserving the message itself.
	const numImages = 2500
	const imageBytes = 1024
	blocks := make([]map[string]any, 0, numImages+1)
	for i := 0; i < numImages; i++ {
		data := make([]byte, imageBytes)
		for j := range data {
			data[j] = 'A'
		}
		blocks = append(blocks, map[string]any{
			"type": "image",
			"source": map[string]any{
				"type":       "base64",
				"media_type": "image/jpeg",
				"data":       string(data),
			},
		})
	}
	// Add a text block at the end (the actual user prompt) so the
	// non-image tokens are non-zero and shrinkMessageImages has a real
	// budget to work with.
	blocks = append(blocks, map[string]any{
		"type": "text",
		"text": "Please describe what you see in these images.",
	})

	messages := []map[string]any{
		{"role": "system", "content": "You are a helpful assistant. IMPORTANT_SYSTEM_INSTRUCTION"},
		{"role": "user", "content": blocks},
	}
	payload := map[string]any{
		"model":      "minimax-m3:cloud",
		"max_tokens": 10,
		"messages":   messages,
	}
	body, err := json.Marshal(payload)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	t.Logf("original body: %d bytes, %d messages (%d images in last msg)",
		len(body), len(messages), numImages)

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var got map[string]any
		_ = json.NewDecoder(r.Body).Decode(&got)
		msgs, _ := got["messages"].([]any)
		var hasSystem bool
		var lastMsgImages int
		var lastMsgTexts int
		if len(msgs) > 0 {
			if lastMsg, ok := msgs[len(msgs)-1].(map[string]any); ok {
				if content, ok := lastMsg["content"].([]any); ok {
					for _, b := range content {
						if bm, ok := b.(map[string]any); ok {
							switch bm["type"] {
							case "image":
								lastMsgImages++
							case "text":
								lastMsgTexts++
							}
						}
					}
				}
			}
		}
		for _, m := range msgs {
			if mm, ok := m.(map[string]any); ok {
				if role, _ := mm["role"].(string); role == "system" {
					hasSystem = true
					break
				}
			}
		}
		fmt.Fprintf(w, `{"upstream_bytes":%d,"upstream_message_count":%d,"has_system":%t,"last_msg_images":%d,"last_msg_texts":%d}`,
			r.ContentLength, len(msgs), hasSystem, lastMsgImages, lastMsgTexts)
	}))
	defer upstream.Close()
	cloudProxyBaseURL = upstream.URL
	t.Cleanup(func() { cloudProxyBaseURL = defaultCloudProxyBaseURL })

	req := httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", "ollama")
	req.Header.Set("anthropic-version", "2023-06-01")
	rec := httptest.NewRecorder()

	r := gin.New()
	r.POST("/v1/messages", cloudPassthroughMiddleware(cloudErrRemoteInferenceUnavailable), func(c *gin.Context) {
		t.Fatal("handler should not be reached for cloud-passthrough")
	})
	r.ServeHTTP(rec, req)

	respBody := rec.Body.String()
	if rec.Code == http.StatusBadRequest && strings.Contains(respBody, "failed to read request body") {
		t.Fatalf("got the b574cc90 failure pattern: HTTP 400, body=%q", respBody)
	}
	if rec.Code != http.StatusOK {
		t.Fatalf("expected upstream 200, got HTTP %d: %s", rec.Code, respBody)
	}

	// System message must survive the truncation, the user message must
	// survive (with images dropped), and at least one text block must
	// be preserved so the model still has a prompt.
	var upstreamResp struct {
		Bytes        int  `json:"upstream_bytes"`
		MessageCount int  `json:"upstream_message_count"`
		HasSystem    bool `json:"has_system"`
		LastMsgImages int `json:"last_msg_images"`
		LastMsgTexts  int `json:"last_msg_texts"`
	}
	if err := json.Unmarshal([]byte(respBody), &upstreamResp); err != nil {
		t.Fatalf("upstream response is not valid JSON: %v: %s", err, respBody)
	}
	if !upstreamResp.HasSystem {
		t.Fatalf("system message was dropped by truncation: %s", respBody)
	}
	if upstreamResp.MessageCount != len(messages) {
		t.Fatalf("expected message count to be preserved (system + user); got %d, want %d",
			upstreamResp.MessageCount, len(messages))
	}
	if upstreamResp.LastMsgImages >= numImages {
		t.Fatalf("expected images to be dropped from last message; got %d/%d",
			upstreamResp.LastMsgImages, numImages)
	}
	if upstreamResp.LastMsgImages == 0 {
		t.Fatalf("expected some images to survive in last message; got 0")
	}
	if upstreamResp.LastMsgTexts == 0 {
		t.Fatalf("expected the text prompt block to survive in last message; got 0")
	}
	t.Logf("truncated from %d to %d images in last msg (upstream bytes: %d)",
		numImages, upstreamResp.LastMsgImages, upstreamResp.Bytes)
}

// TestTruncateJSONMessages is a direct unit test for the truncation
// function: builds a synthetic body, runs truncateJSONMessages with a
// forced small limit, and checks the result.
func TestTruncateJSONMessages(t *testing.T) {
	t.Run("no-op when under the limit", func(t *testing.T) {
		body := []byte(`{"messages":[{"role":"user","content":"hi"}]}`)
		out := truncateJSONMessages(body, 1_000_000)
		if string(out) != string(body) {
			t.Fatalf("body changed unexpectedly: got %s", out)
		}
	})

	t.Run("no-op when no messages field", func(t *testing.T) {
		body := []byte(`{"model":"x"}`)
		out := truncateJSONMessages(body, 1)
		if string(out) != string(body) {
			t.Fatalf("body changed unexpectedly: got %s", out)
		}
	})

	t.Run("truncates oldest non-system messages", func(t *testing.T) {
		// 10 messages × 4000 chars ≈ 10,000 tokens. With a 4000-token
		// limit, we should keep roughly the last 4 messages.
		messages := []string{}
		for i := 0; i < 10; i++ {
			messages = append(messages, fmt.Sprintf(`{"role":"user","content":"%s"}`, strings.Repeat("A", 4000)))
		}
		body := []byte(`{"model":"x","messages":[` + strings.Join(messages, ",") + `]}`)

		out := truncateJSONMessages(body, 4000)
		// Verify the body is smaller than the original.
		if len(out) >= len(body) {
			t.Fatalf("truncated body should be smaller: orig=%d, out=%d", len(body), len(out))
		}
		// Verify the LAST message (which is the most recent) survived.
		if !strings.Contains(string(out), strings.Repeat("A", 4000)) {
			t.Fatalf("last message (the most recent) was dropped: %s", out)
		}
		// Verify the FIRST message (the oldest) was dropped.
		// The first message would have been the first chunk of As, but
		// since they're all identical strings, we instead check that the
		// message count shrank.
		var doc map[string]any
		if err := json.Unmarshal(out, &doc); err != nil {
			t.Fatalf("output is not valid JSON: %v", err)
		}
		msgs, _ := doc["messages"].([]any)
		if len(msgs) >= 10 {
			t.Fatalf("expected <10 messages after truncation, got %d", len(msgs))
		}
		if len(msgs) < 1 {
			t.Fatalf("expected at least 1 message after truncation, got %d", len(msgs))
		}
	})

	t.Run("preserves system messages from the dropped prefix", func(t *testing.T) {
		// 5 user messages, then a system message, then 5 more user
		// messages. With a tight limit, the first 5 should be dropped but
		// the system message should be preserved.
		prefix := []string{
			`{"role":"user","content":"` + strings.Repeat("A", 2000) + `"}`,
			`{"role":"user","content":"` + strings.Repeat("B", 2000) + `"}`,
			`{"role":"user","content":"` + strings.Repeat("C", 2000) + `"}`,
			`{"role":"user","content":"` + strings.Repeat("D", 2000) + `"}`,
			`{"role":"user","content":"` + strings.Repeat("E", 2000) + `"}`,
		}
		system := `{"role":"system","content":"IMPORTANT_SYSTEM_INSTRUCTION"}`
		suffix := []string{
			`{"role":"user","content":"` + strings.Repeat("F", 200) + `"}`,
			`{"role":"user","content":"` + strings.Repeat("G", 200) + `"}`,
			`{"role":"user","content":"` + strings.Repeat("H", 200) + `"}`,
		}
		body := []byte(`{"model":"x","messages":[` +
			strings.Join(prefix, ",") + "," +
			system + "," +
			strings.Join(suffix, ",") +
			`]}`)

		out := truncateJSONMessages(body, 1000) // 1000 tokens ≈ 4000 chars
		outStr := string(out)
		if !strings.Contains(outStr, "IMPORTANT_SYSTEM_INSTRUCTION") {
			t.Fatalf("system message was dropped: %s", outStr)
		}
		// The oldest user messages (all As, then Bs) should be gone.
		if strings.Contains(outStr, strings.Repeat("A", 2000)) {
			t.Fatalf("oldest user message should be dropped, but it survived: %s", outStr)
		}
	})

	t.Run("preserves non-message fields like tools and stream", func(t *testing.T) {
		body := []byte(`{"model":"x","stream":true,"tools":[{"name":"x"}],"messages":[{"role":"user","content":"` +
			strings.Repeat("X", 4000) + `"},{"role":"user","content":"` +
			strings.Repeat("Y", 4000) + `"}]}`)
		out := truncateJSONMessages(body, 100)
		outStr := string(out)
		if !strings.Contains(outStr, `"stream":true`) {
			t.Fatalf("stream field was dropped: %s", outStr)
		}
		if !strings.Contains(outStr, `"tools":[`) {
			t.Fatalf("tools field was dropped: %s", outStr)
		}
	})
}
