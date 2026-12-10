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

package llminternal

import (
	"errors"
	"iter"
	"maps"
	"reflect"
	"sync"
	"sync/atomic"

	"github.com/a2aproject/a2a-go/log"
	"google.golang.org/genai"

	"google.golang.org/adk/agent"
	"google.golang.org/adk/model"
	"google.golang.org/adk/session"
)

// Keeps an open live connection's system instruction and tools up to date.
// Reference: adk-python src/google/adk/live/_context_updater.py.

type requestProcessor = func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]

// liveContextProcessors build the system instruction and tools, and are rerun
// on every rebuild. basicRequestProcessor is included (unlike adk-python) so a
// rebuild starts from the same base config as the initial preprocess.
var liveContextProcessors = []requestProcessor{
	basicRequestProcessor,
	toolProcessor,
	instructionsRequestProcessor,
	identityRequestProcessor,
	nlPlanningRequestProcessor,
	outputSchemaRequestProcessor,
	AgentTransferRequestProcessor,
}

// liveSkippedProcessors cannot change the system instruction or tools, or
// have side effects (events, contents) a rebuild must not repeat.
var liveSkippedProcessors = []requestProcessor{
	authPreprocessor,
	RequestConfirmationRequestProcessor,
	ContentsRequestProcessor,
	codeExecutionRequestProcessor,
	removeDisplayNameIfExists,
}

func processorPointer(p requestProcessor) uintptr {
	return reflect.ValueOf(p).Pointer()
}

func processorSet(processors []requestProcessor) map[uintptr]bool {
	set := make(map[uintptr]bool, len(processors))
	for _, p := range processors {
		set[processorPointer(p)] = true
	}
	return set
}

var (
	liveContextProcessorSet = processorSet(liveContextProcessors)
	liveSkippedProcessorSet = processorSet(liveSkippedProcessors)
)

// liveContextUpdater updates the system instruction and tools of one live
// connection.
//
// update and markTurnEnded may be called from different goroutines: the send
// loop calls update, the receive loop calls markTurnEnded and current.
type liveContextUpdater struct {
	flow *Flow
	conn model.LiveContextUpdater

	// enabled is only read and written by the send loop.
	enabled bool
	// turnEnded makes the next update rebuild. It starts true so the first call
	// always rebuilds, picking up state saved while (re)connecting.
	turnEnded atomic.Bool
	// eventsSeen and stateSeen are only used by the send loop.
	eventsSeen int
	stateSeen  map[string]any

	// mu guards req. A committed update swaps in a new request instead of
	// mutating the old one, so a request returned by current is never changed.
	mu  sync.RWMutex
	req *model.LLMRequest
}

// newLiveContextUpdater returns an updater for conn. Updates are disabled when
// RunConfig turns them off, compositional function calling is on, the flow has
// request processors a rebuild cannot rerun or skip, or conn cannot take
// context updates.
func newLiveContextUpdater(ctx agent.InvocationContext, f *Flow, conn model.LiveConnection, req *model.LLMRequest) *liveContextUpdater {
	u := &liveContextUpdater{flow: f, req: req}
	u.turnEnded.Store(true)

	cfg := ctx.RunConfig()
	if !cfg.LiveContextUpdatesEnabled() || (cfg != nil && cfg.SupportCFC) {
		return u
	}
	if unknown := unknownLiveProcessors(f); unknown > 0 {
		log.Info(ctx, "Live context updates are off: a rebuild cannot rerun some request processors",
			"agent", ctx.Agent().Name(), "unknown_processors", unknown)
		return u
	}
	updater, ok := conn.(model.LiveContextUpdater)
	if !ok {
		log.Info(ctx, "Live context updates are off: the live connection does not implement SendContextUpdate",
			"agent", ctx.Agent().Name(), "connection", reflect.TypeOf(conn).String())
		return u
	}
	u.conn = updater
	u.enabled = true
	return u
}

// unknownLiveProcessors counts the flow's request processors that a rebuild
// can neither rerun nor skip.
func unknownLiveProcessors(f *Flow) int {
	n := 0
	for _, p := range f.RequestProcessors {
		ptr := processorPointer(p)
		if !liveContextProcessorSet[ptr] && !liveSkippedProcessorSet[ptr] {
			n++
		}
	}
	return n
}

// current returns the request with the latest system instruction and tools.
// The returned request is never mutated by the updater.
func (u *liveContextUpdater) current() *model.LLMRequest {
	u.mu.RLock()
	defer u.mu.RUnlock()
	return u.req
}

// markTurnEnded makes the next update rebuild.
//
// The receive loop calls it as soon as the model ends a turn, before the
// turn's end is saved to the session, so a request sent in between still gets
// the new instruction and tools.
func (u *liveContextUpdater) markTurnEnded() {
	u.turnEnded.Store(true)
}

// update sends the system instruction and tools if they changed.
//
// It rebuilds only if a turn ended or an event changed the session state since
// the last call; a turn end also covers changes outside state, such as an
// instruction provider's. Failures are logged and never end the live session.
func (u *liveContextUpdater) update(ctx agent.InvocationContext) {
	if !u.enabled {
		return
	}
	sess := ctx.Session()
	if sess == nil {
		return
	}

	turnEnded := u.turnEnded.Load()
	eventsLen := sess.Events().Len()
	if !turnEnded && eventsLen == u.eventsSeen {
		return
	}
	u.eventsSeen = eventsLen

	state := maps.Collect(sess.State().All())
	if !turnEnded && u.stateSeen != nil && reflect.DeepEqual(state, u.stateSeen) {
		return
	}
	// Cleared before the rebuild, so a turn end during it is kept.
	u.turnEnded.Store(false)
	u.stateSeen = state

	cur := u.current()
	scratch, err := u.build(ctx, cur)
	if err != nil {
		log.Error(ctx, "Failed to rebuild the live instruction and tools", err, "agent", ctx.Agent().Name())
		return
	}

	instruction := liveSystemInstruction(scratch)
	instructionChanged := !reflect.DeepEqual(instruction, liveSystemInstruction(cur))
	tools := configTools(scratch)
	toolsChanged := !reflect.DeepEqual(tools, configTools(cur))
	if !instructionChanged && !toolsChanged {
		return
	}

	var update genai.LiveClientContextUpdate
	if instructionChanged {
		update.SystemInstruction = systemInstructionForUpdate(instruction)
	}
	if toolsChanged {
		update.Tools = &genai.LiveClientContextUpdateTools{Tools: tools}
	}
	if err := u.conn.SendContextUpdate(update); err != nil {
		if errors.Is(err, model.ErrLiveContextUpdateUnsupported) {
			log.Warn(ctx, "Live connection cannot update the instruction or tools in place; changes apply from the next live run",
				"agent", ctx.Agent().Name(), "error", err)
			u.enabled = false
			return
		}
		log.Error(ctx, "Failed to send the live instruction and tools", err, "agent", ctx.Agent().Name())
		return
	}
	log.Info(ctx, "Sent live context update", "agent", ctx.Agent().Name(),
		"instruction_changed", instructionChanged, "tools_changed", toolsChanged)

	// Reconnects build their setup from the committed request.
	u.commit(cur, scratch, instruction, tools)
}

// build reruns the processors that make the system instruction and tools on
// a scratch request, in the flow's order, then runs the tools' own request
// processing like Flow.preprocess.
func (u *liveContextUpdater) build(ctx agent.InvocationContext, cur *model.LLMRequest) (*model.LLMRequest, error) {
	scratch := &model.LLMRequest{Model: cur.Model}
	for _, p := range u.flow.RequestProcessors {
		if !liveContextProcessorSet[processorPointer(p)] {
			continue
		}
		for _, err := range p(ctx, scratch, u.flow) {
			if err != nil {
				return nil, err
			}
		}
	}
	if u.flow.Tools != nil {
		if err := toolPreprocess(ctx, scratch, u.flow.Tools); err != nil {
			return nil, err
		}
	}
	return scratch, nil
}

// commit swaps in a copy of cur that carries the new system instruction and
// tools. cur itself is left untouched, since the receive loop may be using it.
func (u *liveContextUpdater) commit(cur, scratch *model.LLMRequest, instruction *genai.Content, tools []*genai.Tool) {
	next := *cur

	cfg := genai.GenerateContentConfig{}
	if cur.Config != nil {
		cfg = *cur.Config
	}
	if scratch.Config != nil {
		cfg.SystemInstruction = scratch.Config.SystemInstruction
	} else {
		cfg.SystemInstruction = nil
	}
	cfg.Tools = tools
	next.Config = &cfg

	liveCfg := genai.LiveConnectConfig{}
	if cur.LiveConnectConfig != nil {
		liveCfg = *cur.LiveConnectConfig
	}
	liveCfg.SystemInstruction = instruction
	liveCfg.Tools = tools
	next.LiveConnectConfig = &liveCfg

	next.Tools = scratch.Tools

	u.mu.Lock()
	u.req = &next
	u.mu.Unlock()
}

// liveSystemInstruction returns the instruction a live connection is set up
// with: RunLive connects with LiveConnectConfig.SystemInstruction.
func liveSystemInstruction(req *model.LLMRequest) *genai.Content {
	if req == nil || req.LiveConnectConfig == nil {
		return nil
	}
	return req.LiveConnectConfig.SystemInstruction
}

func configTools(req *model.LLMRequest) []*genai.Tool {
	if req == nil || req.Config == nil {
		return nil
	}
	return req.Config.Tools
}

// systemInstructionForUpdate returns the instruction to send. An instruction
// that became empty is sent as an empty text, which clears it. Like
// adk-python, the content is sent with the system role.
func systemInstructionForUpdate(instruction *genai.Content) *genai.Content {
	if instruction == nil {
		return &genai.Content{Role: "system", Parts: []*genai.Part{genai.NewPartFromText("")}}
	}
	return &genai.Content{Role: "system", Parts: instruction.Parts}
}
