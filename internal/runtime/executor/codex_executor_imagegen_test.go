package executor

import (
	"bytes"
	"mime/multipart"
	"testing"

	cliproxyauth "github.com/router-for-me/CLIProxyAPI/v7/sdk/cliproxy/auth"
	"github.com/tidwall/gjson"
)

func TestEnsureImageGenerationTool_NoTools(t *testing.T) {
	body := []byte(`{"model":"gpt-5.4","input":"draw a cat"}`)
	result := ensureImageGenerationTool(body, "gpt-5.4", nil)

	tools := gjson.GetBytes(result, "tools")
	if !tools.IsArray() {
		t.Fatalf("expected tools array, got %v", tools.Type)
	}
	arr := tools.Array()
	if len(arr) != 1 {
		t.Fatalf("expected 1 tool, got %d", len(arr))
	}
	if arr[0].Get("type").String() != "image_generation" {
		t.Fatalf("expected type=image_generation, got %s", arr[0].Get("type").String())
	}
	if arr[0].Get("output_format").String() != "png" {
		t.Fatalf("expected output_format=png, got %s", arr[0].Get("output_format").String())
	}
}

func TestEnsureImageGenerationTool_ExistingToolsWithoutImageGen(t *testing.T) {
	body := []byte(`{"model":"gpt-5.4","tools":[{"type":"function","name":"get_weather","parameters":{}}]}`)
	result := ensureImageGenerationTool(body, "gpt-5.4", nil)

	tools := gjson.GetBytes(result, "tools")
	arr := tools.Array()
	if len(arr) != 2 {
		t.Fatalf("expected 2 tools, got %d", len(arr))
	}
	if arr[0].Get("type").String() != "function" {
		t.Fatalf("expected first tool type=function, got %s", arr[0].Get("type").String())
	}
	if arr[1].Get("type").String() != "image_generation" {
		t.Fatalf("expected second tool type=image_generation, got %s", arr[1].Get("type").String())
	}
}

func TestEnsureImageGenerationTool_AlreadyPresent(t *testing.T) {
	body := []byte(`{"model":"gpt-5.4","tools":[{"type":"image_generation","output_format":"webp"},{"type":"function","name":"f1"}]}`)
	result := ensureImageGenerationTool(body, "gpt-5.4", nil)

	tools := gjson.GetBytes(result, "tools")
	arr := tools.Array()
	if len(arr) != 2 {
		t.Fatalf("expected 2 tools (no duplicate), got %d", len(arr))
	}
	if arr[0].Get("output_format").String() != "webp" {
		t.Fatalf("expected original output_format=webp preserved, got %s", arr[0].Get("output_format").String())
	}
}

func TestEnsureImageGenerationTool_EmptyToolsArray(t *testing.T) {
	body := []byte(`{"model":"gpt-5.4","tools":[]}`)
	result := ensureImageGenerationTool(body, "gpt-5.4", nil)

	tools := gjson.GetBytes(result, "tools")
	arr := tools.Array()
	if len(arr) != 1 {
		t.Fatalf("expected 1 tool, got %d", len(arr))
	}
	if arr[0].Get("type").String() != "image_generation" {
		t.Fatalf("expected type=image_generation, got %s", arr[0].Get("type").String())
	}
}

func TestEnsureImageGenerationTool_WebSearchAndImageGen(t *testing.T) {
	body := []byte(`{"model":"gpt-5.4","tools":[{"type":"web_search"}]}`)
	result := ensureImageGenerationTool(body, "gpt-5.4", nil)

	tools := gjson.GetBytes(result, "tools")
	arr := tools.Array()
	if len(arr) != 2 {
		t.Fatalf("expected 2 tools, got %d", len(arr))
	}
	if arr[0].Get("type").String() != "web_search" {
		t.Fatalf("expected first tool type=web_search, got %s", arr[0].Get("type").String())
	}
	if arr[1].Get("type").String() != "image_generation" {
		t.Fatalf("expected second tool type=image_generation, got %s", arr[1].Get("type").String())
	}
}

func TestEnsureImageGenerationTool_GPT53CodexSparkDoesNotInjectTool(t *testing.T) {
	body := []byte(`{"model":"gpt-5.3-codex-spark","input":"draw a cat"}`)
	result := ensureImageGenerationTool(body, "gpt-5.3-codex-spark", nil)

	if string(result) != string(body) {
		t.Fatalf("expected body to be unchanged, got %s", string(result))
	}
	if gjson.GetBytes(result, "tools").Exists() {
		t.Fatalf("expected no tools for gpt-5.3-codex-spark, got %s", gjson.GetBytes(result, "tools").Raw)
	}
}

func TestEnsureImageGenerationTool_FreeCodexAuthDoesNotInjectTool(t *testing.T) {
	body := []byte(`{"model":"gpt-5.4","input":"draw a cat"}`)
	freeAuth := &cliproxyauth.Auth{
		Provider:   "codex",
		Attributes: map[string]string{"plan_type": "free"},
	}
	result := ensureImageGenerationTool(body, "gpt-5.4", freeAuth)

	if string(result) != string(body) {
		t.Fatalf("expected body to be unchanged, got %s", string(result))
	}
	if gjson.GetBytes(result, "tools").Exists() {
		t.Fatalf("expected no tools for free codex auth, got %s", gjson.GetBytes(result, "tools").Raw)
	}
}

func TestCodexPrepareOpenAIImageGenerationJSONPreservesN(t *testing.T) {
	prepared, err := codexPrepareOpenAIImageGenerationJSON(
		[]byte(`{"model":"gpt-image-2","prompt":"draw two cats","size":"1024x1024","n":2}`),
		"",
	)
	if err != nil {
		t.Fatalf("codexPrepareOpenAIImageGenerationJSON error: %v", err)
	}

	if got := gjson.GetBytes(prepared.Body, "tools.0.action").String(); got != "generate" {
		t.Fatalf("tools.0.action = %q, want generate; body=%s", got, string(prepared.Body))
	}
	if got := gjson.GetBytes(prepared.Body, "tools.0.n").Int(); got != 2 {
		t.Fatalf("tools.0.n = %d, want 2; body=%s", got, string(prepared.Body))
	}
}

func TestCodexPrepareOpenAIImageEditJSONPreservesN(t *testing.T) {
	prepared, err := codexPrepareOpenAIImageEditJSON(
		[]byte(`{"model":"gpt-image-2","prompt":"edit twice","images":[{"image_url":"data:image/png;base64,AA=="}],"n":2}`),
		"",
	)
	if err != nil {
		t.Fatalf("codexPrepareOpenAIImageEditJSON error: %v", err)
	}

	if got := gjson.GetBytes(prepared.Body, "tools.0.action").String(); got != "edit" {
		t.Fatalf("tools.0.action = %q, want edit; body=%s", got, string(prepared.Body))
	}
	if got := gjson.GetBytes(prepared.Body, "tools.0.n").Int(); got != 2 {
		t.Fatalf("tools.0.n = %d, want 2; body=%s", got, string(prepared.Body))
	}
}

func TestCodexPrepareOpenAIImageEditMultipartPreservesN(t *testing.T) {
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	if err := writer.WriteField("model", "gpt-image-2"); err != nil {
		t.Fatalf("write model field: %v", err)
	}
	if err := writer.WriteField("prompt", "edit two variants"); err != nil {
		t.Fatalf("write prompt field: %v", err)
	}
	if err := writer.WriteField("n", "2"); err != nil {
		t.Fatalf("write n field: %v", err)
	}
	part, err := writer.CreateFormFile("image", "ref.png")
	if err != nil {
		t.Fatalf("create image field: %v", err)
	}
	if _, err := part.Write([]byte("png-data")); err != nil {
		t.Fatalf("write image field: %v", err)
	}
	if err := writer.Close(); err != nil {
		t.Fatalf("close multipart writer: %v", err)
	}

	prepared, err := codexPrepareOpenAIImageEditMultipart(body.Bytes(), "", writer.FormDataContentType())
	if err != nil {
		t.Fatalf("codexPrepareOpenAIImageEditMultipart error: %v", err)
	}

	if got := gjson.GetBytes(prepared.Body, "tools.0.action").String(); got != "edit" {
		t.Fatalf("tools.0.action = %q, want edit; body=%s", got, string(prepared.Body))
	}
	if got := gjson.GetBytes(prepared.Body, "tools.0.n").Int(); got != 2 {
		t.Fatalf("tools.0.n = %d, want 2; body=%s", got, string(prepared.Body))
	}
	if got := gjson.GetBytes(prepared.Body, "input.0.content.1.type").String(); got != "input_image" {
		t.Fatalf("input image part type = %q, want input_image; body=%s", got, string(prepared.Body))
	}
}
