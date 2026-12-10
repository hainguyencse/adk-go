// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package llmagent_test

import (
	"context"
	"iter"
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/agent"
	"google.golang.org/adk/agent/llmagent"
	"google.golang.org/adk/model"
	"google.golang.org/adk/runner"
	"google.golang.org/adk/session"
	"google.golang.org/adk/tool"
	"google.golang.org/adk/tool/functiontool"
)

// liveFakeLLM connects to a single liveFakeConn.
type liveFakeLLM struct {
	conn *liveFakeConn
}

func (m *liveFakeLLM) Name() string { return "gemini-3.1-flash-live-preview" }

func (m *liveFakeLLM) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {}
}

func (m *liveFakeLLM) Connect(ctx context.Context, req *model.LLMRequest) (model.LiveConnection, error) {
	return m.conn, nil
}

// liveFakeConn records what the flow sends and lets a test push responses.
type liveFakeConn struct {
	updateErr error

	mu       sync.Mutex
	sent     []string // "content", "realtime" or "update", in send order
	updates  []genai.LiveClientContextUpdate
	signal   chan string
	resps    chan *model.LLMResponse
	errs     chan error
	closeErr sync.Once
}

var _ model.LiveContextUpdater = (*liveFakeConn)(nil)

func newLiveFakeConn() *liveFakeConn {
	return &liveFakeConn{
		signal: make(chan string, 100),
		resps:  make(chan *model.LLMResponse, 100),
		errs:   make(chan error),
	}
}

func (c *liveFakeConn) record(kind string) {
	c.mu.Lock()
	c.sent = append(c.sent, kind)
	c.mu.Unlock()
	c.signal <- kind
}

func (c *liveFakeConn) SendHistory(contents []*genai.Content) error { return nil }

func (c *liveFakeConn) SendContent(content *genai.Content) error {
	c.record("content")
	return nil
}

func (c *liveFakeConn) SendRealtime(input *genai.LiveRealtimeInput) error {
	c.record("realtime")
	return nil
}

func (c *liveFakeConn) SendContextUpdate(update genai.LiveClientContextUpdate) error {
	c.mu.Lock()
	c.updates = append(c.updates, update)
	c.mu.Unlock()
	c.record("update")
	return c.updateErr
}

func (c *liveFakeConn) Receive(ctx context.Context) (<-chan *model.LLMResponse, <-chan error) {
	return c.resps, c.errs
}

func (c *liveFakeConn) Close() error {
	c.closeErr.Do(func() { close(c.errs) })
	return nil
}

func (c *liveFakeConn) snapshot() ([]string, []genai.LiveClientContextUpdate) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]string(nil), c.sent...), append([]genai.LiveClientContextUpdate(nil), c.updates...)
}

// waitFor waits until the connection sends kind, failing on anything else.
func (c *liveFakeConn) waitFor(t *testing.T, kind string) {
	t.Helper()
	select {
	case got := <-c.signal:
		if got != kind {
			t.Fatalf("connection sent %q, want %q", got, kind)
		}
	case <-time.After(5 * time.Second):
		t.Fatalf("timed out waiting for the connection to send %q", kind)
	}
}

// liveHarness runs one live session against a liveFakeConn.
type liveHarness struct {
	conn  *liveFakeConn
	queue *agent.LiveRequestQueue
	done  chan struct{}
	errs  []error
}

func startLive(t *testing.T, conn *liveFakeConn, cfg llmagent.Config, runCfg agent.RunConfig, state map[string]any) *liveHarness {
	t.Helper()
	return startLiveWithHook(t, conn, cfg, runCfg, state, nil)
}

// startLiveWithHook is startLive with onEvent called for every event RunLive
// yields; RunLive's send loop waits while onEvent runs.
func startLiveWithHook(t *testing.T, conn *liveFakeConn, cfg llmagent.Config, runCfg agent.RunConfig, state map[string]any, onEvent func(*session.Event)) *liveHarness {
	t.Helper()
	cfg.Name = "live_agent"
	cfg.Model = &liveFakeLLM{conn: conn}
	a, err := llmagent.New(cfg)
	if err != nil {
		t.Fatalf("llmagent.New: %v", err)
	}

	sessionService := session.InMemoryService()
	if _, err := sessionService.Create(t.Context(), &session.CreateRequest{
		AppName: "app", UserID: "user", SessionID: "session", State: state,
	}); err != nil {
		t.Fatalf("create session: %v", err)
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: a, SessionService: sessionService})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}

	h := &liveHarness{conn: conn, queue: agent.NewLiveRequestQueue(100), done: make(chan struct{})}
	runCfg.StreamingMode = agent.StreamingModeBidi
	runCfg.ResponseModalities = []genai.Modality{genai.ModalityText}
	go func() {
		defer close(h.done)
		for ev, err := range r.RunLive(t.Context(), "user", "session", h.queue, runCfg) {
			if err != nil {
				h.errs = append(h.errs, err)
				continue
			}
			if onEvent != nil {
				onEvent(ev)
			}
		}
	}()
	t.Cleanup(func() {
		h.queue.Close()
		select {
		case <-h.done:
		case <-time.After(5 * time.Second):
			t.Error("timed out waiting for RunLive to end")
		}
		for _, err := range h.errs {
			t.Errorf("RunLive error: %v", err)
		}
	})
	return h
}

func (h *liveHarness) sendText(t *testing.T, text string) {
	t.Helper()
	h.queue.SendContent(genai.NewContentFromText(text, genai.RoleUser))
	h.conn.waitFor(t, "content")
}

func instructionText(c *genai.Content) string {
	if c == nil {
		return ""
	}
	var b strings.Builder
	for _, p := range c.Parts {
		b.WriteString(p.Text)
	}
	return b.String()
}

func declarationNames(tools []*genai.Tool) []string {
	var names []string
	for _, tl := range tools {
		for _, d := range tl.FunctionDeclarations {
			names = append(names, d.Name)
		}
	}
	return names
}

type setTierArgs struct {
	Tier string `json:"tier"`
}

func newSetTierTool(t *testing.T) tool.Tool {
	t.Helper()
	tl, err := functiontool.New(functiontool.Config{Name: "set_tier", Description: "Sets the tier."},
		func(ctx tool.Context, args setTierArgs) (map[string]any, error) {
			if err := ctx.State().Set("tier", args.Tier); err != nil {
				return nil, err
			}
			return map[string]any{"ok": true}, nil
		})
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}
	return tl
}

func TestLiveContextUpdate_StateChanges(t *testing.T) {
	conn := newLiveFakeConn()
	h := startLive(t, conn, llmagent.Config{
		Instruction: "Customer tier: {tier}.",
		Tools:       []tool.Tool{newSetTierTool(t)},
	}, agent.RunConfig{}, map[string]any{"tier": "basic"})

	// Nothing changed since the connection was set up: no update.
	h.sendText(t, "hi")

	// A state delta from the client updates the instruction only.
	h.queue.SendStateDelta(map[string]any{"tier": "vip"})
	conn.waitFor(t, "update")
	_, updates := conn.snapshot()
	if got := instructionText(updates[0].SystemInstruction); !strings.Contains(got, "Customer tier: vip.") {
		t.Errorf("instruction = %q, want it to contain %q", got, "Customer tier: vip.")
	}
	if updates[0].Tools != nil {
		t.Errorf("tools sent although they did not change: %v", declarationNames(updates[0].Tools.Tools))
	}

	// A tool that changes state updates the instruction before its response.
	conn.resps <- &model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{
		FunctionCall: &genai.FunctionCall{ID: "call-1", Name: "set_tier", Args: map[string]any{"tier": "gold"}},
	}}}}
	conn.waitFor(t, "update")
	conn.waitFor(t, "content") // the function response
	_, updates = conn.snapshot()
	if got := instructionText(updates[1].SystemInstruction); !strings.Contains(got, "Customer tier: gold.") {
		t.Errorf("instruction = %q, want it to contain %q", got, "Customer tier: gold.")
	}

	// A turn end rebuilds, but nothing changed: no update.
	conn.resps <- &model.LLMResponse{TurnComplete: true}
	h.sendText(t, "again")

	// Content with a state delta updates before the content is sent.
	h.queue.Send(agent.LiveRequest{
		Content:    genai.NewContentFromText("upgrade me", genai.RoleUser),
		StateDelta: map[string]any{"tier": "platinum"},
	})
	conn.waitFor(t, "update")
	conn.waitFor(t, "content")

	sent, updates := conn.snapshot()
	if len(updates) != 3 {
		t.Fatalf("got %d context updates, want 3; sent: %v", len(updates), sent)
	}
	if got := instructionText(updates[2].SystemInstruction); !strings.Contains(got, "Customer tier: platinum.") {
		t.Errorf("instruction = %q, want it to contain %q", got, "Customer tier: platinum.")
	}
}

// unlockToolset exposes secret_tool once state "unlocked" is true.
type unlockToolset struct {
	secret tool.Tool
}

func (ts *unlockToolset) Name() string             { return "unlock_toolset" }
func (ts *unlockToolset) NeedsMidTurnReload() bool { return true }

func (ts *unlockToolset) Tools(ctx agent.ReadonlyContext) ([]tool.Tool, error) {
	unlocked, err := ctx.ReadonlyState().Get("unlocked")
	if err != nil || unlocked != true {
		return nil, nil
	}
	return []tool.Tool{ts.secret}, nil
}

func TestLiveContextUpdate_DynamicToolset(t *testing.T) {
	secret, err := functiontool.New(functiontool.Config{Name: "secret_tool", Description: "A secret."},
		func(ctx tool.Context, args struct{}) (map[string]any, error) { return nil, nil })
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}
	conn := newLiveFakeConn()
	h := startLive(t, conn, llmagent.Config{
		Instruction: "Static instruction.",
		Toolsets:    []tool.Toolset{&unlockToolset{secret: secret}},
	}, agent.RunConfig{}, map[string]any{"unlocked": false})

	h.sendText(t, "hi")
	h.queue.SendStateDelta(map[string]any{"unlocked": true})
	conn.waitFor(t, "update")

	_, updates := conn.snapshot()
	if updates[0].SystemInstruction != nil {
		t.Errorf("instruction sent although it did not change: %q", instructionText(updates[0].SystemInstruction))
	}
	if updates[0].Tools == nil {
		t.Fatal("tools not sent")
	}
	if got := declarationNames(updates[0].Tools.Tools); len(got) != 1 || got[0] != "secret_tool" {
		t.Errorf("tools = %v, want [secret_tool]", got)
	}
}

func TestLiveContextUpdate_Disabled(t *testing.T) {
	disabled := false
	conn := newLiveFakeConn()
	h := startLive(t, conn, llmagent.Config{Instruction: "Customer tier: {tier}."},
		agent.RunConfig{EnableLiveContextUpdates: &disabled}, map[string]any{"tier": "basic"})

	h.queue.SendStateDelta(map[string]any{"tier": "vip"})
	h.sendText(t, "hi") // processed after the state delta

	if sent, updates := conn.snapshot(); len(updates) != 0 {
		t.Errorf("got %d context updates with updates disabled; sent: %v", len(updates), sent)
	}
}

func TestLiveContextUpdate_UnsupportedModelStopsUpdates(t *testing.T) {
	conn := newLiveFakeConn()
	conn.updateErr = model.ErrLiveContextUpdateUnsupported
	h := startLive(t, conn, llmagent.Config{Instruction: "Customer tier: {tier}."},
		agent.RunConfig{}, map[string]any{"tier": "basic"})

	h.queue.SendStateDelta(map[string]any{"tier": "vip"})
	conn.waitFor(t, "update")
	h.queue.SendStateDelta(map[string]any{"tier": "gold"})
	h.sendText(t, "hi")

	if sent, updates := conn.snapshot(); len(updates) != 1 {
		t.Errorf("got %d context updates, want 1 before updates stop; sent: %v", len(updates), sent)
	}
}

// A tool that changes state only through its event's StateDelta, without
// ctx.State().Set, must still update the instruction before its response is
// sent. That needs the function response event saved before the rebuild.
//
// A slow client holds the send loop on the function call event while the tool
// runs, so the function response event (liveCh) and the function response
// request (queue) are both ready when the loop selects again: the case where
// the send loop could rebuild before the event is saved.
func TestLiveContextUpdate_ToolStateDeltaOnly(t *testing.T) {
	setTier, err := functiontool.New(functiontool.Config{Name: "set_tier", Description: "Sets the tier."},
		func(ctx tool.Context, args setTierArgs) (map[string]any, error) {
			if ctx.Actions().StateDelta == nil {
				ctx.Actions().StateDelta = map[string]any{}
			}
			ctx.Actions().StateDelta["tier"] = args.Tier
			return map[string]any{"ok": true}, nil
		})
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}
	conn := newLiveFakeConn()
	slowClient := func(ev *session.Event) {
		if len(ev.FunctionCalls()) > 0 {
			time.Sleep(50 * time.Millisecond)
		}
	}
	h := startLiveWithHook(t, conn, llmagent.Config{
		Instruction: "Customer tier: {tier}.",
		Tools:       []tool.Tool{setTier},
	}, agent.RunConfig{}, map[string]any{"tier": "basic"}, slowClient)

	h.sendText(t, "hi")
	conn.resps <- &model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{
		FunctionCall: &genai.FunctionCall{ID: "call-1", Name: "set_tier", Args: map[string]any{"tier": "gold"}},
	}}}}
	conn.waitFor(t, "update")
	conn.waitFor(t, "content") // the function response

	_, updates := conn.snapshot()
	if got := instructionText(updates[0].SystemInstruction); !strings.Contains(got, "Customer tier: gold.") {
		t.Errorf("instruction = %q, want it to contain %q", got, "Customer tier: gold.")
	}
}
