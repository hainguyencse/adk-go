// Copyright 2025 Google LLC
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
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"maps"
	"net"
	"slices"
	"strings"
	"sync"

	"github.com/a2aproject/a2a-go/log"
	"github.com/google/uuid"
	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/agent"
	"google.golang.org/adk/internal/agent/parentmap"
	"google.golang.org/adk/internal/agent/runconfig"
	icontext "google.golang.org/adk/internal/context"
	"google.golang.org/adk/internal/llminternal/googlellm"
	"google.golang.org/adk/internal/plugininternal/plugincontext"
	"google.golang.org/adk/internal/telemetry"
	"google.golang.org/adk/internal/toolinternal"
	"google.golang.org/adk/internal/utils"
	"google.golang.org/adk/model"
	"google.golang.org/adk/platform"
	"google.golang.org/adk/session"
	"google.golang.org/adk/tool"
	"google.golang.org/adk/tool/toolconfirmation"
)

var ErrModelNotConfigured = errors.New("model not configured; ensure Model is set in llmagent.Config")

// maxLiveReconnectAttempts mirrors Python's DEFAULT_MAX_RECONNECT_ATTEMPTS.
const maxLiveReconnectAttempts = 5

func isRetryableLiveCloseError(err error) bool {
	var closeErr *websocket.CloseError
	if !errors.As(err, &closeErr) {
		return false
	}

	switch closeErr.Code {
	case websocket.CloseNormalClosure,
		websocket.CloseAbnormalClosure,
		websocket.CloseInternalServerErr:
		return true
	default:
		return false
	}
}

type BeforeModelCallback func(ctx agent.CallbackContext, llmRequest *model.LLMRequest) (*model.LLMResponse, error)

type AfterModelCallback func(ctx agent.CallbackContext, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error)

type OnModelErrorCallback func(ctx agent.CallbackContext, llmRequest *model.LLMRequest, llmResponseError error) (*model.LLMResponse, error)

type BeforeToolCallback func(ctx tool.Context, tool tool.Tool, args map[string]any) (map[string]any, error)

type AfterToolCallback func(ctx tool.Context, tool tool.Tool, args, result map[string]any, err error) (map[string]any, error)

type OnToolErrorCallback func(ctx tool.Context, tool tool.Tool, args map[string]any, err error) (map[string]any, error)

type Flow struct {
	Model model.LLM

	Tools                 []tool.Tool
	RequestProcessors     []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]
	ResponseProcessors    []func(ctx agent.InvocationContext, req *model.LLMRequest, resp *model.LLMResponse) error
	BeforeModelCallbacks  []BeforeModelCallback
	AfterModelCallbacks   []AfterModelCallback
	OnModelErrorCallbacks []OnModelErrorCallback
	BeforeToolCallbacks   []BeforeToolCallback
	AfterToolCallbacks    []AfterToolCallback
	OnToolErrorCallbacks  []OnToolErrorCallback
	AudioCacheManager     *AudioCacheManager
}

var (
	DefaultRequestProcessors = []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{
		basicRequestProcessor,
		toolProcessor,
		authPreprocessor,
		RequestConfirmationRequestProcessor,
		instructionsRequestProcessor,
		identityRequestProcessor,
		ContentsRequestProcessor,
		// Some implementations of NL Planning mark planning contents as thoughts in the post processor.
		// Since these need to be unmarked, NL Planning should be after contentsRequestProcessor.
		nlPlanningRequestProcessor,
		// Code execution should be after contentsRequestProcessor as it mutates the contents
		// to optimize data files.
		codeExecutionRequestProcessor,
		outputSchemaRequestProcessor,
		AgentTransferRequestProcessor,
		removeDisplayNameIfExists,
	}
	DefaultResponseProcessors = []func(ctx agent.InvocationContext, req *model.LLMRequest, resp *model.LLMResponse) error{
		nlPlanningResponseProcessor,
		codeExecutionResponseProcessor,
	}
)

func (f *Flow) Run(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		for {
			var lastEvent *session.Event
			for ev, err := range f.runOneStep(ctx) {
				if err != nil {
					yield(nil, err)
					return
				}
				// forward the event first.
				if !yield(ev, nil) {
					return
				}
				lastEvent = ev
			}
			if lastEvent == nil || lastEvent.IsFinalResponse() {
				return
			}
			if lastEvent.LLMResponse.Partial {
				// The last event is a partial streaming response (e.g., reached
				// max token limit during streaming, or a sub-agent emitted
				// partial events). The turn is complete so we simply return
				// instead of looping again.
				return
			}
		}
	}
}

type liveResult struct {
	event     *session.Event
	err       error
	reconnect bool
}

func (f *Flow) RunLive(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		if f.Model == nil {
			yield(nil, fmt.Errorf("agent %q: %w", ctx.Agent().Name(), ErrModelNotConfigured))
			return
		}

		req := &model.LLMRequest{
			Model: f.Model.Name(),
			// clone to new LiveConnectConfig.
			// runconfig.FromContext(ctx).LiveConnectConfig is ptr
			// Flow:
			// -  rootAgent: new LLMRequest with LiveConnectConfig[1]
			// -> subAgent: change LiveConnectConfig from ctx and attach to create new LLMRequest [2]. At this step LiveConnectConfig[1] will be modified
			// -> rootAgent when subAgent done and transfer back to rootAgent LiveConnectConfig[1] is modified.
			// Solution: should clone new config instead of pass by ref
			LiveConnectConfig: clone(runconfig.FromContext(ctx).LiveConnectConfig),
		}

		// Preprocess before calling the LLM.
		for ev, err := range f.preprocess(ctx, req) {
			if err != nil {
				yield(nil, err)
				return
			}
			if ev != nil {
				if !yield(ev, nil) {
					return
				}
			}
		}
		if ctx.Ended() {
			return
		}

		// TODO: Enable Resumability when disconnect suddendly

		log.Info(ctx, "Flow.RunLive start", "agent", ctx.Agent().Name(), "branch", ctx.Branch())
		attempt := 1
		needsContentRefresh := false
		for {
			if needsContentRefresh && ctx.LiveSessionResumptionHandle() == "" {
				if err := rebuildContents(ctx, req); err != nil {
					yield(nil, err)
					return
				}
			}
			needsContentRefresh = false
			// Handle resumption connection
			if handle := ctx.LiveSessionResumptionHandle(); handle != "" {
				log.Info(ctx, "Resuming live session", "handle", handle, "attempt", attempt)
				attempt += 1

				if req.LiveConnectConfig == nil {
					req.LiveConnectConfig = &genai.LiveConnectConfig{}
				}
				if req.LiveConnectConfig.SessionResumption == nil {
					req.LiveConnectConfig.SessionResumption = &genai.SessionResumptionConfig{}
				}
				req.LiveConnectConfig.SessionResumption.Handle = handle
				// Only set Transparent for Vertex AI; the Gemini API backend
				// explicitly rejects it.
				if googlellm.GetGoogleLLMVariant(f.Model) == genai.BackendVertexAI {
					req.LiveConnectConfig.SessionResumption.Transparent = true
				}
			}

			if len(req.Config.Tools) > 0 {
				req.LiveConnectConfig.Tools = req.Config.Tools
			}

			liveConn, err := f.Model.Connect(ctx, req)
			if err != nil {
				yield(nil, err)
				return
			}

			// Live message send from receiver
			liveCh := make(chan liveResult, 1)
			// Next Agent Name to Transfer
			type transferInfo struct {
				agentName string
			}
			transferAgentCh := make(chan transferInfo, 1)
			// Signals GoAway-initiated graceful close → reconnect with saved handle
			reconnectCh := make(chan struct{}, 1)
			// Signals task_completed tool response → terminate RunLive permanently
			taskCompletedCh := make(chan struct{}, 1)
			// Use to wait receiver messages process done before transfer to next agent
			receiverDone := make(chan struct{})
			goAwayReceived := false

			var closeOnce sync.Once
			closeSession := func() {
				closeOnce.Do(func() {
					liveConn.Close()
				})
			}

			err = liveConn.SendHistory(req.Contents)
			if err != nil {
				closeSession()
				yield(nil, err)
				return
			}

			// Keeps the connection's system instruction and tools up to date.
			// Shared so the receiver can report turn ends to the sender.
			contextUpdater := newLiveContextUpdater(ctx, f, liveConn, req)

			// Receiver
			go func() {
				defer close(receiverDone)

				resps, errs := liveConn.Receive(ctx)
				for {
					select {
					case llmResponse, ok := <-resps:
						// Reset attempt counter on successful communication.
						attempt = 1
						if !ok {
							resps = nil // disable this case; wait for errs or ctx.Done()
							continue
						}

						if llmResponse.LiveSessionResumptionUpdate != nil {
							ctx.SetLiveSessionResumptionHandle(llmResponse.LiveSessionResumptionUpdate.NewHandle)
						}

						if llmResponse.LiveGoAway != nil {
							goAwayReceived = true
						}

						// TODO: Enable Resumability when disconnect suddendly

						if llmResponse.TurnComplete || llmResponse.Interrupted {
							// Marked here because the session saves the turn's end later.
							contextUpdater.markTurnEnded()
						}

						modelResponseEvent := session.NewEvent(ctx.InvocationID())
						modelResponseEvent.Content = llmResponse.Content
						modelResponseEvent.Author = f.getAuthorForEvent(ctx, llmResponse)
						modelResponseEvent.OutputTranscription = llmResponse.OutputTranscription
						modelResponseEvent.InputTranscription = llmResponse.InputTranscription

						for ev, err := range f.postprocessLive(ctx, contextUpdater.current(), llmResponse, modelResponseEvent) {
							if err != nil {
								liveCh <- liveResult{err: err}
								return
							}

							if ctx.RunConfig().SaveLiveBlob &&
								ev.Content != nil &&
								ev.Content.Parts != nil &&
								ev.Content.Parts[0].InlineData != nil &&
								strings.HasPrefix(ev.Content.Parts[0].InlineData.MIMEType, "audio/") {

								audioBlob := &genai.Blob{
									Data:     ev.Content.Parts[0].InlineData.Data,
									MIMEType: ev.Content.Parts[0].InlineData.MIMEType,
								}

								if err := f.AudioCacheManager.CacheAudio(ctx, audioBlob, "output"); err != nil {
									// TODO: handle error
								}
							}

							liveCh <- liveResult{event: ev}

							// Function Response must response to LLM via LiveRequestQueue
							// Send back to queue to make sure correct order of events.
							// For example:
							// - Function Call output -> Function Response -> LLM
							// - App can manually send Function Response -> LLM
							if hasFunctionResponse(ev.Content) && !hasTaskCompleted(ev.Content) {
								ctx.LiveRequestQueue().SendContent(ev.Content)
							}

							if hasTaskCompleted(ev.Content) {
								taskCompletedCh <- struct{}{}
								return
							}

							// Transfer to agent function response
							if ev.Content != nil && ev.Content.Parts != nil && len(ev.Content.Parts) > 0 && ev.Content.Parts[0].FunctionResponse != nil && ev.Content.Parts[0].FunctionResponse.Name == "transfer_to_agent" {
								if ev != nil && ev.Actions.TransferToAgent != "" {
									info := transferInfo{agentName: ev.Actions.TransferToAgent}
									transferAgentCh <- info
									return
								}
							}
						}

						// TODO: Enable Resumability when disconnect suddendly

						if ctx.Err() != nil {
							return
						}

					case err, ok := <-errs:
						if !ok {
							if goAwayReceived && ctx.LiveSessionResumptionHandle() != "" {
								reconnectCh <- struct{}{}
							}
							return
						}
						if err != nil {
							// After GoAway, any connection close is the expected server-initiated
							// shutdown — reconnect transparently instead of surfacing an error.
							if goAwayReceived && ctx.LiveSessionResumptionHandle() != "" {
								reconnectCh <- struct{}{}
								return
							}
							// WebSocket close codes 1000 (normal), 1006 (abnormal), and 1011
							// (internal server error) indicate a recoverable connection drop.
							// Reconnect transparently with the session handle, mirroring Python's
							// handling of ConnectionClosedOK / APIError codes 1000, 1006, and 1011.
							if isRetryableLiveCloseError(err) && ctx.LiveSessionResumptionHandle() != "" {
								if attempt > maxLiveReconnectAttempts {
									log.Error(ctx, "Max reconnection attempts reached", err, "attempt", attempt)
									liveCh <- liveResult{err: err}
									return
								}

								log.Error(ctx, "Connection lost, reconnecting with session handle", err, "attempt", attempt)
								reconnectCh <- struct{}{}
								return
							}
							if errors.Is(err, net.ErrClosed) {
								return
							}
							liveCh <- liveResult{err: err}
							return
						}

					case <-ctx.Done():
						return
					}

				}
			}()

			// Ensure session is closed and receiver has exited before this iteration returns.
			defer func() {
				closeSession()
				<-receiverDone
			}()

			// Sender
		sendLoop:
			for {
				liveRequestQueue := ctx.LiveRequestQueue()
				select {
				case <-ctx.Done():
					return

					// LLM Event -> app: InputTranscription, OutputTranscription, FunctionCall, FunctionResponse
				case result := <-liveCh:
					if result.err != nil {
						yield(nil, result.err)
						return
					}

					if result.event != nil {
						if !yield(result.event, nil) {
							return
						}
					}

				case info := <-transferAgentCh: // Transfer to next agent
					// Close current session and wait for goroutine to exit.
					closeSession()
					<-receiverDone
					// Reconnect with the latest instruction and tools.
					req = contextUpdater.current()

					// The receiver sends the function response event to liveCh before
					// signaling transferAgentCh. If select picked transferAgentCh first,
					// that event is still buffered — drain it so it gets saved to the session.
				drainLiveCh:
					for {
						select {
						case result := <-liveCh:
							if result.err != nil {
								yield(nil, result.err)
								return
							}
							if result.event != nil {
								if !yield(result.event, nil) {
									return
								}
							}
						default:
							break drainLiveCh
						}
					}

					// Clear the resumption handle: the session it belonged to is now
					// closed, and the next agent has different tools/instructions so
					// it must start a fresh Gemini Live session.
					ctx.SetLiveSessionResumptionHandle("")

					nextAgent := f.agentToRun(ctx, info.agentName)
					if nextAgent == nil {
						yield(nil, fmt.Errorf("failed to find agent: %s", info.agentName))
						return
					}

					// Run sub-agent on the main goroutine. The iterator function
					// stays alive, so the caller keeps sending to liveRequestQueue.
					for ev, err := range nextAgent.RunLive(ctx) {
						if !yield(ev, err) || err != nil {
							return
						}
					}
					// Each agent owns its own LiveConnectConfig copy
					// so sub-agents cannot contaminate this agent's SystemInstruction.
					// Clear the resumption handle left by sub-agents so this agent starts a
					// fresh Gemini Live session, not a continuation of the sub-agent's session.
					ctx.SetLiveSessionResumptionHandle("")
					if req.LiveConnectConfig != nil {
						req.LiveConnectConfig.SessionResumption = nil
					}
					needsContentRefresh = true
					break sendLoop

				case <-taskCompletedCh:
					closeSession()
					<-receiverDone

					// Drain any pending event (e.g., the task_completed function response)
					// for the same reason as the transferAgentCh drain above.
				drainLiveChTaskCompleted:
					for {
						select {
						case result := <-liveCh:
							if result.err != nil {
								yield(nil, result.err)
								return
							}
							if result.event != nil {
								if !yield(result.event, nil) {
									return
								}
							}
						default:
							break drainLiveChTaskCompleted
						}
					}
					return

				case <-reconnectCh:
					log.Info(ctx, "Reconnect session")
					closeSession()
					<-receiverDone
					// Reconnect with the latest instruction and tools.
					req = contextUpdater.current()
					break sendLoop

					// User Event -> LiveRequestQueue -> LLM
				case liveReq, ok := <-liveRequestQueue.Chan():
					if !ok || liveReq.Close {
						return
					}

					isFuncResp := liveReq.Content != nil && hasFunctionResponse(liveReq.Content)
					// The state change goes on the user content event, unless there
					// is none or realtime input is sent before it.
					contentEventCreated := liveReq.Content != nil && !isFuncResp
					hasRealtime := liveReq.Realtime != nil

					if isFuncResp && contextUpdater.enabled {
						// The receiver queues a function response right after handing
						// its event to liveCh. Save that event first, so the tool's
						// state changes are in the session before the rebuild.
						for pending := true; pending; {
							select {
							case result := <-liveCh:
								if result.err != nil {
									yield(nil, result.err)
									return
								}
								if result.event != nil && !yield(result.event, nil) {
									return
								}
							default:
								pending = false
							}
						}
					}

					if len(liveReq.StateDelta) > 0 && (!contentEventCreated || hasRealtime) {
						stateEvent := session.NewEvent(ctx.InvocationID())
						stateEvent.Author = "user"
						stateEvent.Branch = ctx.Branch()
						stateEvent.Actions.StateDelta = liveReq.StateDelta
						if !yield(stateEvent, nil) {
							return
						}
					}

					if !contentEventCreated || hasRealtime {
						contextUpdater.update(ctx)
					}

					if liveReq.Realtime != nil {
						if ctx.RunConfig().SaveLiveBlob &&
							liveReq.Realtime.Audio != nil &&
							strings.HasPrefix(liveReq.Realtime.Audio.MIMEType, "audio/") {
							err := f.AudioCacheManager.CacheAudio(ctx, liveReq.Realtime.Audio, "input")
							if err != nil {
								// TODO: handle error
							}
						}

						err = liveConn.SendRealtime(liveReq.Realtime)
						if err != nil {
							yield(nil, err)
							return
						}
					}

					if liveReq.Content != nil {
						// Match Python's _send_to_model: persist user text content
						// to the session so that sub-agents see it after transfer.
						// Skip function responses - they are handled separately.
						if !isFuncResp {
							if liveReq.Content.Role == "" {
								liveReq.Content.Role = "user"
							}
							userEvent := session.NewEvent(ctx.InvocationID())
							userEvent.Author = "user"
							userEvent.Branch = ctx.Branch()
							userEvent.LLMResponse = model.LLMResponse{
								Content: liveReq.Content,
							}
							if len(liveReq.StateDelta) > 0 && !hasRealtime {
								userEvent.Actions.StateDelta = liveReq.StateDelta
							}
							if !yield(userEvent, nil) {
								return
							}
							contextUpdater.update(ctx)
						}

						err := liveConn.SendContent(liveReq.Content)
						if err != nil {
							yield(nil, err)
							return
						}
					}
				}
			}
		}
	}
}

func (f *Flow) runOneStep(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		if f.Model == nil {
			yield(nil, fmt.Errorf("agent %q: %w", ctx.Agent().Name(), ErrModelNotConfigured))
			return
		}

		req := &model.LLMRequest{
			Model: f.Model.Name(),
		}

		// Preprocess before calling the LLM.
		for ev, err := range f.preprocess(ctx, req) {
			if err != nil {
				yield(nil, err)
				return
			}
			if ev != nil {
				if !yield(ev, nil) {
					return
				}
			}
		}
		if ctx.Ended() {
			return
		}
		// Create event to pass to callback state delta
		stateDelta := make(map[string]any)
		artifactDelta := make(map[string]int64)
		// Calls the LLM.
		for resp, err := range f.callLLM(ctx, req, stateDelta, artifactDelta) {
			if err != nil {
				yield(nil, err)
				return
			}
			if err := f.postprocess(ctx, req, resp); err != nil {
				yield(nil, err)
				return
			}
			// Skip the model response event if there is no content and no error code.
			// This is needed for the code executor to trigger another loop according to
			// adk-python src/google/adk/flows/llm_flows/base_llm_flow.py BaseLlmFlow._postprocess_async.
			if resp.Content == nil && resp.ErrorCode == "" && !resp.Interrupted {
				continue
			}

			// TODO: temporarily convert
			tools := make(map[string]tool.Tool)
			for k, v := range req.Tools {
				tool, ok := v.(tool.Tool)
				if !ok {
					if !yield(nil, fmt.Errorf("unexpected tool type %T for tool %v", v, k)) {
						return
					}
				}
				tools[k] = tool
			}

			// Build the event and yield.
			modelResponseEvent := f.finalizeModelResponseEvent(ctx, resp, tools, stateDelta)
			if !yield(modelResponseEvent, nil) {
				return
			}
			// TODO: generate and yield an auth event if needed.

			if resp.Partial {
				continue
			}
			// Handle function calls.
			ev, err := f.handleFunctionCalls(ctx, tools, resp.LLMResponse, nil)
			if err != nil {
				yield(nil, err)
				return
			}
			if ev == nil {
				// nothing to yield/process.
				continue
			}

			toolConfirmationEvent := generateRequestConfirmationEvent(ctx, modelResponseEvent, ev)
			// Persist completed tool results before a consumer pauses for approval.
			if !yield(ev, nil) {
				return
			}
			if toolConfirmationEvent != nil {
				if !yield(toolConfirmationEvent, nil) {
					return
				}
			}

			// If the model response is structured, yield it as a final model response event.
			outputSchemaResponse, err := retrieveStructuredModelResponse(ev)
			if err != nil {
				yield(nil, err)
				return
			}
			if outputSchemaResponse != "" {
				if !yield(createFinalModelResponseEvent(ctx, outputSchemaResponse), nil) {
					return
				}
			}
			// Actually handle "transfer_to_agent" tool. The function call sets the ev.Actions.TransferToAgent field.
			// We are following python's execution flow which is
			//   BaseLlmFlow._postprocess_async
			//    -> _postprocess_handle_function_calls_async
			// TODO(hakim): figure out why this isn't handled by the runner.
			if ev.Actions.TransferToAgent == "" {
				return
			}
			nextAgent := f.agentToRun(ctx, ev.Actions.TransferToAgent)
			if nextAgent == nil {
				yield(nil, fmt.Errorf("failed to find agent: %s", ev.Actions.TransferToAgent))
				return
			}
			for ev, err := range nextAgent.Run(ctx) {
				if !yield(ev, err) || err != nil { // forward
					return
				}
			}
		}
	}
}

func (f *Flow) preprocess(ctx agent.InvocationContext, req *model.LLMRequest) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		// apply request processor functions to the request in the configured order.
		for _, processor := range f.RequestProcessors {
			for ev, err := range processor(ctx, req, f) {
				if err != nil {
					yield(nil, err)
					return
				}
				if ev != nil {
					yield(ev, nil)
				}
			}
		}

		if f.Tools != nil {
			if err := toolPreprocess(ctx, req, f.Tools); err != nil {
				yield(nil, err)
			}
		}
	}
}

func (f *Flow) postprocessLive(ctx agent.InvocationContext, llmRequest *model.LLMRequest, llmResponse *model.LLMResponse, modelResponseEvent *session.Event) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		responseWithEventID := newResponseWithEventID(llmResponse)
		if err := f.postprocess(ctx, llmRequest, responseWithEventID); err != nil {
			yield(nil, err)
			return
		}

		if llmResponse.Content == nil &&
			llmResponse.ErrorCode == "" &&
			!llmResponse.Interrupted &&
			!llmResponse.TurnComplete &&
			llmResponse.InputTranscription == nil &&
			llmResponse.OutputTranscription == nil &&
			llmResponse.UsageMetadata == nil {
			return
		}

		if llmResponse.InputTranscription != nil {
			modelResponseEvent.InputTranscription = llmResponse.InputTranscription
			modelResponseEvent.Partial = llmResponse.Partial
			yield(modelResponseEvent, nil)
			return
		}

		if llmResponse.OutputTranscription != nil {
			modelResponseEvent.OutputTranscription = llmResponse.OutputTranscription
			modelResponseEvent.Partial = llmResponse.Partial
			yield(modelResponseEvent, nil)
			return
		}

		// Flush audio caches based on control events using configurable settings
		if ctx.RunConfig().SaveLiveBlob {
			flushedEvents := f.handleControlEventFlush(ctx, llmResponse)
			for _, ev := range flushedEvents {
				if !yield(ev, nil) {
					return
				}
			}

			// if len(flushedEvents) > 0 {
			// 	// NOTE below return is O.K. for now, because currently we only flush
			// 	// events on interrupted or turn_complete. turn_complete is a pure
			// 	// control event and interrupted is not with content but those content
			// 	// is ignorable because model is already interrupted. If we have other
			// 	// case to flush events in the future that are not pure control events,
			// 	// we should not return here.
			// 	return
			// }
		}

		// Resolve tools
		tools := make(map[string]tool.Tool)
		for k, v := range llmRequest.Tools {
			tool, ok := v.(tool.Tool)
			if !ok {
				yield(nil, fmt.Errorf("unexpected tool type %T for tool %v", v, k))
				return
			}
			tools[k] = tool
		}

		stateDelta := make(map[string]any)
		newResponseWithEventID := newResponseWithEventID(llmResponse)
		newModelResponseEvent := f.finalizeModelResponseEvent(ctx, newResponseWithEventID, tools, stateDelta)
		if !yield(newModelResponseEvent, nil) {
			return
		}

		if len(newModelResponseEvent.FunctionCalls()) > 0 {
			functionResponseEvent, err := f.handleFunctionCalls(ctx, tools, llmResponse, nil)
			if err != nil {
				yield(nil, err)
				return
			}
			if functionResponseEvent != nil {
				if !yield(functionResponseEvent, nil) {
					return
				}
			}
		}
	}
}

// toolPreprocess runs tool preprocess on the given request
// If a tool set is encountered, it's expanded recursively in DFS fashion.
// TODO: check need/feasibility of running this concurrently.
func toolPreprocess(ctx agent.InvocationContext, req *model.LLMRequest, tools []tool.Tool) error {
	for _, t := range tools {
		requestProcessor, ok := t.(toolinternal.RequestProcessor)
		if !ok {
			return fmt.Errorf("tool %q does not implement RequestProcessor() method", t.Name())
		}
		// TODO: how to prevent mutation on this?
		toolCtx := toolinternal.NewToolContext(ctx, "", &session.EventActions{}, nil)
		if err := requestProcessor.ProcessRequest(toolCtx, req); err != nil {
			return err
		}
	}
	return nil
}

func newResponseWithEventID(resp *model.LLMResponse) *responseWithEventID {
	return &responseWithEventID{resp, uuid.New().String()}
}

func (f *Flow) callLLM(ctx agent.InvocationContext, req *model.LLMRequest, stateDelta map[string]any, artifactDelta map[string]int64) iter.Seq2[*responseWithEventID, error] {
	return func(yield func(*responseWithEventID, error) bool) {
		pluginManager := pluginManagerFromContext(ctx)
		if pluginManager != nil {
			cctx := icontext.NewCallbackContextWithDelta(ctx, stateDelta, artifactDelta)
			callbackResponse, callbackErr := pluginManager.RunBeforeModelCallback(cctx, req)
			if callbackResponse != nil || callbackErr != nil {
				yield(newResponseWithEventID(callbackResponse), callbackErr)
				return
			}
		}

		for _, callback := range f.BeforeModelCallbacks {
			cctx := icontext.NewCallbackContextWithDelta(ctx, stateDelta, artifactDelta)
			callbackResponse, callbackErr := callback(cctx, req)

			if callbackResponse != nil || callbackErr != nil {
				yield(newResponseWithEventID(callbackResponse), callbackErr)
				return
			}
		}

		// TODO: Set _ADK_AGENT_NAME_LABEL_KEY in req.GenerateConfig.Labels
		// to help with slicing the billing reports on a per-agent basis.

		// TODO: RunLive mode when invocation_context.run_config.support_cfc is true.
		streamingMode := runconfig.FromContext(ctx).StreamingMode
		useStream := streamingMode == runconfig.StreamingModeSSE

		for resp, err := range generateContent(ctx, f.Model, req, useStream) {
			if err != nil {
				cbResp, cbErr := f.runOnModelErrorCallbacks(ctx, req, stateDelta, artifactDelta, err)
				if cbErr != nil {
					yield(nil, cbErr)
					return
				}
				if cbResp == nil {
					yield(nil, err)
					return
				}
				resp = &responseWithEventID{
					LLMResponse: cbResp,
					eventID:     resp.eventID,
				}
				err = cbErr
			}
			// Function call ID is optional in genai API and some models do not use the field.
			// Set it in case after model callbacks use it.
			utils.PopulateClientFunctionCallID(resp.Content)

			callbackResp, callbackErr := f.runAfterModelCallbacks(ctx, resp.LLMResponse, stateDelta, artifactDelta, err)
			// TODO: check if we should stop iterator on the first error from stream or continue yielding next results.
			if callbackErr != nil {
				yield(nil, callbackErr)
				return
			}

			if callbackResp != nil {
				resp := &responseWithEventID{
					LLMResponse: callbackResp,
					eventID:     resp.eventID,
				}
				if !yield(resp, nil) {
					return
				}
				continue
			}

			// TODO: check if we should stop iterator on the first error from stream or continue yielding next results.
			if err != nil {
				yield(nil, err)
				return
			}

			if !yield(resp, nil) {
				return
			}
		}
	}
}

type responseWithEventID struct {
	*model.LLMResponse
	eventID string
}

// generateContent wraps the LLM call with tracing and logging.
// The generate_content span should cover only calls to LLM. Plugins and callbacks should be outside of this span.
func generateContent(ctx agent.InvocationContext, m model.LLM, req *model.LLMRequest, useStream bool) iter.Seq2[*responseWithEventID, error] {
	return func(yield func(*responseWithEventID, error) bool) {
		spanCtx, span := telemetry.StartGenerateContentSpan(ctx, telemetry.StartGenerateContentSpanParams{
			ModelName:    m.Name(),
			InvocationID: ctx.InvocationID(),
		})
		ctx = ctx.WithContext(spanCtx)
		backend := googlellm.GetGoogleLLMVariant(m)
		// Log request before calling the model.
		telemetry.LogRequest(ctx, req, backend)

		var lastResponse responseWithEventID
		var lastErr error
		spanEnded := false
		endSpanAndTrackResult := func() {
			if spanEnded {
				// Return to avoid spamming the logs with "span already ended" errors.
				return
			}
			telemetry.TraceGenerateContentResult(span, telemetry.TraceGenerateContentResultParams{
				Response: lastResponse.LLMResponse,
				EventID:  lastResponse.eventID,
				Error:    lastErr,
			})
			span.End()
			spanEnded = true
		}
		// Ensure that the span is ended in case of error or if none final responses are yielded before the yield returns false.
		defer endSpanAndTrackResult()
		for resp, err := range m.GenerateContent(ctx, req, useStream) {
			response := newResponseWithEventID(resp)
			lastResponse = *response
			lastErr = err
			// Complete the span immediately to avoid capturing the upstream yield processing time.
			if err != nil {
				endSpanAndTrackResult()
			} else if !resp.Partial {
				// Log only final responses.
				telemetry.LogResponse(ctx, resp, backend)
				endSpanAndTrackResult()
			}
			if !yield(response, err) {
				return
			}
		}
	}
}

func (f *Flow) runAfterModelCallbacks(ctx agent.InvocationContext, llmResp *model.LLMResponse, stateDelta map[string]any, artifactDelta map[string]int64, llmErr error) (*model.LLMResponse, error) {
	pluginManager := pluginManagerFromContext(ctx)
	if pluginManager != nil {
		cctx := icontext.NewCallbackContextWithDelta(ctx, stateDelta, artifactDelta)
		callbackResponse, callbackErr := pluginManager.RunAfterModelCallback(cctx, llmResp, llmErr)
		if callbackResponse != nil || callbackErr != nil {
			return callbackResponse, callbackErr
		}
	}

	for _, callback := range f.AfterModelCallbacks {
		cctx := icontext.NewCallbackContextWithDelta(ctx, stateDelta, artifactDelta)
		callbackResponse, callbackErr := callback(cctx, llmResp, llmErr)

		if callbackResponse != nil || callbackErr != nil {
			return callbackResponse, callbackErr
		}
	}

	return nil, nil
}

func (f *Flow) runOnModelErrorCallbacks(ctx agent.InvocationContext, llmReq *model.LLMRequest, stateDelta map[string]any, artifactDelta map[string]int64, llmErr error) (*model.LLMResponse, error) {
	pluginManager := pluginManagerFromContext(ctx)
	if pluginManager != nil {
		cctx := icontext.NewCallbackContextWithDelta(ctx, stateDelta, artifactDelta)
		callbackResponse, callbackErr := pluginManager.RunOnModelErrorCallback(cctx, llmReq, llmErr)
		if callbackResponse != nil || callbackErr != nil {
			return callbackResponse, callbackErr
		}
	}

	for _, callback := range f.OnModelErrorCallbacks {
		cctx := icontext.NewCallbackContextWithDelta(ctx, stateDelta, artifactDelta)
		callbackResponse, callbackErr := callback(cctx, llmReq, llmErr)

		if callbackResponse != nil || callbackErr != nil {
			return callbackResponse, callbackErr
		}
	}

	return nil, nil
}

func (f *Flow) postprocess(ctx agent.InvocationContext, req *model.LLMRequest, resp *responseWithEventID) error {
	// apply response processor functions to the response in the configured order.
	for _, processor := range f.ResponseProcessors {
		if err := processor(ctx, req, resp.LLMResponse); err != nil {
			return err
		}
	}
	return nil
}

// hasTaskCompleted returns true if content contains a task_completed function response,
// which signals the RunLive loop to terminate cleanly without reconnection.
func hasTaskCompleted(content *genai.Content) bool {
	if content == nil {
		return false
	}
	for _, p := range content.Parts {
		if p.FunctionResponse != nil && p.FunctionResponse.Name == "task_completed" {
			return true
		}
	}
	return false
}

// hasFunctionResponse returns true if the content contains at least one FunctionResponse part.
func hasFunctionResponse(content *genai.Content) bool {
	if content == nil {
		return false
	}
	for _, p := range content.Parts {
		if p.FunctionResponse != nil {
			return true
		}
	}
	return false
}

func (f *Flow) agentToRun(ctx agent.InvocationContext, agentName string) agent.Agent {
	// NOTE: in python, BaseLlmFlow._get_agent_to_run searches the entire agent
	// tree from the root_agent when processing _postprocess_handle_function_calls_async.
	// I think that is strange. In our version, we check the agents included in transferTarget.
	parents := parentmap.FromContext(ctx)
	agents := transferTargets(ctx.Agent(), parents[ctx.Agent().Name()])
	for _, agent := range agents {
		if agent.Name() == agentName {
			return agent
		}
	}
	return nil
}

func (f *Flow) finalizeModelResponseEvent(ctx agent.InvocationContext, resp *responseWithEventID, tools map[string]tool.Tool, stateDelta map[string]any) *session.Event {
	// FunctionCall & FunctionResponse matching algorithm assumes non-empty function call IDs
	// but function call ID is optional in genai API and some models do not use the field.
	// Generate function call ids. (see functions.populate_client_function_call_id in python SDK)
	utils.PopulateClientFunctionCallID(resp.Content)

	ev := session.NewEvent(ctx.InvocationID())
	ev.ID = resp.eventID // TODO change NewEvent to accept event id
	ev.Author = ctx.Agent().Name()
	ev.Branch = ctx.Branch()
	ev.LLMResponse = *resp.LLMResponse
	ev.Actions.StateDelta = stateDelta

	// Populate ev.LongRunningToolIDs
	ev.LongRunningToolIDs = findLongRunningFunctionCallIDs(resp.Content, tools)

	return ev
}

// findLongRunningFunctionCallIDs iterates over the FunctionCalls and
// returns the callIDs of the long running functions
func findLongRunningFunctionCallIDs(c *genai.Content, tools map[string]tool.Tool) []string {
	set := make(map[string]struct{})
	// Iterate over function calls.
	for _, fc := range utils.FunctionCalls(c) {
		if tool, ok := tools[fc.Name]; ok && fc.ID != "" && tool.IsLongRunning() {
			// If the tool exists and is long-running, add its ID to the set.
			set[fc.ID] = struct{}{}
		}
	}
	// Transform the set (map keys) into a slice.
	return slices.Collect(maps.Keys(set))
}

type fakeTool struct {
	name string
}

func (f *fakeTool) Name() string      { return f.name }
func (*fakeTool) Description() string { return "Tool not found" }
func (*fakeTool) IsLongRunning() bool { return false }

var _ tool.Tool = (*fakeTool)(nil)

// newToolNotFoundError creates an error matching the specific Python format
func newToolNotFoundError(toolName string, availableTools []string) error {
	joinedTools := strings.Join(availableTools, ", ")

	return fmt.Errorf(`tool '%s' not found.
Available tools: %s

Possible causes:
  1. LLM hallucinated the function name - review agent instruction clarity
  2. Tool not registered - verify agent.tools list
  3. Name mismatch - check for typos

Suggested fixes:
  - Review agent instruction to ensure tool usage is clear
  - Verify tool is included in agent.tools list
  - Check for typos in function name`, toolName, joinedTools)
}

// toolCallCacheKey generates a stable cache key from branch, tool name, and args.
// encoding/json marshals map[string]any keys in sorted order, giving a canonical representation.
func toolCallCacheKey(branch, toolName string, args map[string]any) string {
	argsJSON, _ := json.Marshal(args)
	return fmt.Sprintf("branch:%s:tool_name:%s:args:%s", branch, toolName, argsJSON)
}

// handleFunctionCalls calls the functions and returns the function response event.
//
// TODO: accept filters to include/exclude function calls.
func (f *Flow) handleFunctionCalls(ctx agent.InvocationContext, toolsDict map[string]tool.Tool, resp *model.LLMResponse, toolConfirmations map[string]*toolconfirmation.ToolConfirmation) (mergedEvent *session.Event, err error) {
	fnCalls := utils.FunctionCalls(resp.Content)
	toolNames := slices.Collect(maps.Keys(toolsDict))
	// Merged span for parallel tool calls - create only if there is more than one tool call.
	if len(fnCalls) > 1 {
		mergedCtx, mergedToolCallSpan := telemetry.StartTrace(ctx, "execute_tool (merged)")
		ctx = ctx.WithContext(mergedCtx)
		defer func() {
			telemetry.TraceMergedToolCallsResult(mergedToolCallSpan, mergedEvent, err)
			mergedToolCallSpan.End()
		}()
	}
	fnResponseEvents := make([]*session.Event, len(fnCalls))
	// Run concurrently by default, or through the caller's platform.TaskRunner.
	tasks := make([]func(context.Context), len(fnCalls))
	for i, fnCall := range fnCalls {
		tasks[i] = func(taskCtx context.Context) {
			sctx, span := telemetry.StartExecuteToolSpan(taskCtx, telemetry.StartExecuteToolSpanParams{
				ToolName: fnCall.Name,
				Args:     fnCall.Args,
			})
			defer span.End()
			toolCallCtx := ctx.WithContext(sctx)
			var confirmation *toolconfirmation.ToolConfirmation
			if toolConfirmations != nil {
				confirmation = toolConfirmations[fnCall.ID]
			}
			toolCtx := toolinternal.NewToolContext(toolCallCtx, fnCall.ID, &session.EventActions{StateDelta: make(map[string]any)}, confirmation)

			curTool, found := toolsDict[fnCall.Name]

			var result map[string]any
			var cacheHit bool
			if !found {
				err := newToolNotFoundError(fnCall.Name, toolNames)
				result, err = f.runOnToolErrorCallbacks(toolCtx, &fakeTool{name: fnCall.Name}, fnCall.Args, err)
				if err != nil {
					result = map[string]any{"error": err.Error()}
				}
			} else if funcTool, ok := curTool.(toolinternal.FunctionTool); !ok {
				err := newToolNotFoundError(fnCall.Name, toolNames)
				result, err = f.runOnToolErrorCallbacks(toolCtx, &fakeTool{name: fnCall.Name}, fnCall.Args, err)
				if err != nil {
					result = map[string]any{"error": err.Error()}
				}
			} else {
				result, cacheHit = f.callTool(ctx, toolCtx, funcTool, fnCall.Args)
			}

			// A nil result from a long-running tool means that its response will be
			// supplied externally after the operation completes. Do not send an
			// empty FunctionResponse to the model: doing so would prematurely
			// resolve the call and can trigger a duplicate model response when the
			// real result arrives later.
			if result == nil && curTool != nil && curTool.IsLongRunning() {
				return
			}

			functionResponse := &genai.FunctionResponse{
				ID:       fnCall.ID,
				Name:     fnCall.Name,
				Response: result,
			}

			ev := session.NewEvent(ctx.InvocationID())
			ev.LLMResponse = model.LLMResponse{
				Content: &genai.Content{
					Role: "user",
					Parts: []*genai.Part{
						{
							FunctionResponse: functionResponse,
						},
					},
				},
			}
			ev.Author = ctx.Agent().Name()
			ev.Branch = ctx.Branch()
			ev.Actions = *toolCtx.Actions()

			if cacheHit {
				if ev.CustomMetadata == nil {
					ev.CustomMetadata = map[string]any{}
				}

				ev.CustomMetadata["adk_tool_call_cache_hit"] = true
			}

			traceTool := curTool
			if traceTool == nil {
				traceTool = &fakeTool{name: fnCall.Name}
			}
			var toolErr error
			resultErr := result["error"]
			if resultErr != nil {
				if err, ok := resultErr.(error); ok {
					toolErr = err
				} else if errStr, ok := resultErr.(string); ok {
					toolErr = errors.New(errStr)
				}
			}
			telemetry.TraceToolResult(span, telemetry.TraceToolResultParams{
				Description:   traceTool.Description(),
				ResponseEvent: ev,
				Error:         toolErr,
			})

			fnResponseEvents[i] = ev
		}
	}
	platform.RunTasks(ctx, tasks)
	mergedEvent, err = mergeParallelFunctionResponseEvents(fnResponseEvents)
	if err != nil || mergedEvent == nil {
		return mergedEvent, err
	}
	if len(fnCalls) > 1 {
		// Skill activations update the shared state in write order. Keep the
		// latest list when merging tool responses in model call order.
		for key := range mergedEvent.Actions.StateDelta {
			if strings.HasPrefix(key, toolinternal.ActivatedSkillStatePrefix) {
				if latest, err := ctx.Session().State().Get(key); err == nil {
					mergedEvent.Actions.StateDelta[key] = latest
				}
			}
		}
	}
	return mergedEvent, nil
}

func (f *Flow) runOnToolErrorCallbacks(toolCtx tool.Context, tool tool.Tool, fArgs map[string]any, err error) (map[string]any, error) {
	pluginManager := pluginManagerFromContext(toolCtx)
	if pluginManager != nil {
		result, err := pluginManager.RunOnToolErrorCallback(toolCtx, tool, fArgs, err)
		if result != nil || err != nil {
			return result, err
		}
	}
	return f.invokeOnToolErrorCallbacks(toolCtx, tool, fArgs, err)
}

func (f *Flow) executeToolPipeline(toolCtx tool.Context, tool toolinternal.FunctionTool, fArgs map[string]any) map[string]any {
	var response map[string]any
	var err error
	pluginManager := pluginManagerFromContext(toolCtx)
	if pluginManager != nil {
		response, err = pluginManager.RunBeforeToolCallback(toolCtx, tool, fArgs)
	}
	if response == nil && err == nil {
		response, err = f.invokeBeforeToolCallbacks(toolCtx, tool, fArgs)
	}

	if response == nil && err == nil {
		response, err = tool.Run(toolCtx, fArgs)
	}

	var errorResponse map[string]any
	var cbErr error
	if err != nil && pluginManager != nil {
		errorResponse, cbErr = pluginManager.RunOnToolErrorCallback(toolCtx, tool, fArgs, err)
	}
	if err != nil && errorResponse == nil && cbErr == nil {
		errorResponse, cbErr = f.invokeOnToolErrorCallbacks(toolCtx, tool, fArgs, err)
	}
	if errorResponse != nil || cbErr != nil {
		response = errorResponse
		err = cbErr
	}

	var alteredResponse map[string]any
	var alteredErr error
	if pluginManager != nil {
		alteredResponse, alteredErr = pluginManager.RunAfterToolCallback(toolCtx, tool, fArgs, response, err)
	}
	if alteredResponse == nil && alteredErr == nil {
		alteredResponse, alteredErr = f.invokeAfterToolCallbacks(toolCtx, tool, fArgs, response, err)
	}
	if alteredResponse != nil || alteredErr != nil {
		response = alteredResponse
		err = alteredErr
	}

	if err != nil {
		return map[string]any{"error": err.Error()}
	}
	return response
}

func (f *Flow) callTool(invocationCtx agent.InvocationContext, toolCtx tool.Context, tool toolinternal.FunctionTool, fArgs map[string]any) (funcResp map[string]any, hit bool) {
	shouldDeDup := (invocationCtx.RunConfig() != nil && invocationCtx.RunConfig().DedupeToolCalls) || tool.IsLongRunning()
	if shouldDeDup {
		cacheKey := toolCallCacheKey(invocationCtx.Branch(), tool.Name(), fArgs)

		defer func() {
			if funcResp != nil {
				invocationCtx.SetCachedToolResponse(toolCtx, cacheKey, funcResp)
			}
		}()

		funcResp, hit = invocationCtx.GetCachedToolResponse(toolCtx, cacheKey)
		if hit {
			return
		}
	}

	funcResp = f.executeToolPipeline(toolCtx, tool, fArgs)
	return
}

func (f *Flow) invokeBeforeToolCallbacks(toolCtx tool.Context, tool tool.Tool, fArgs map[string]any) (map[string]any, error) {
	for _, callback := range f.BeforeToolCallbacks {
		result, err := callback(toolCtx, tool, fArgs)
		if err != nil {
			return nil, err
		}
		// When a list of callbacks is provided, the callbacks will be called in the
		// order they are listed while a callback returns nil.
		if result != nil {
			return result, nil
		}
	}
	return nil, nil
}

func (f *Flow) invokeAfterToolCallbacks(toolCtx tool.Context, tool toolinternal.FunctionTool, fArgs, fResult map[string]any, fErr error) (map[string]any, error) {
	for _, callback := range f.AfterToolCallbacks {
		result, err := callback(toolCtx, tool, fArgs, fResult, fErr)
		if err != nil {
			return nil, err
		}
		// When a list of callbacks is provided, the callbacks will be called in the
		// order they are listed while a callback returns nil.
		if result != nil {
			return result, nil
		}
	}
	// If no callback returned a result/error, return the original result/error.
	return fResult, fErr
}

func (f *Flow) invokeOnToolErrorCallbacks(toolCtx tool.Context, tool tool.Tool, fArgs map[string]any, fErr error) (map[string]any, error) {
	for _, callback := range f.OnToolErrorCallbacks {
		result, err := callback(toolCtx, tool, fArgs, fErr)
		if err != nil {
			return nil, err
		}
		// When a list of callbacks is provided, the callbacks will be called in the
		// order they are listed while a callback returns nil.
		if result != nil {
			return result, nil
		}
	}
	// If no callback returned a result/error, return the original result/error.
	return nil, fErr
}

func mergeParallelFunctionResponseEvents(events []*session.Event) (*session.Event, error) {
	switch len(events) {
	case 0:
		return nil, nil
	case 1:
		return events[0], nil
	}
	var parts []*genai.Part
	var actions *session.EventActions
	var result *session.Event
	for _, ev := range events {
		if ev == nil || ev.LLMResponse.Content == nil {
			continue
		}
		if result == nil {
			result = ev
		}
		parts = append(parts, ev.LLMResponse.Content.Parts...)
		actions = mergeEventActions(actions, &ev.Actions)
	}
	// Every call may be a deferred long-running call, in which case there is
	// no FunctionResponse event to merge yet.
	if result == nil {
		return nil, nil
	}
	result.LLMResponse = model.LLMResponse{
		Content: &genai.Content{
			Role:  "user",
			Parts: parts,
		},
	}
	result.Actions = *actions
	return result, nil
}

func mergeEventActions(base, other *session.EventActions) *session.EventActions {
	// flows/llm_flows/functions.py merge_parallel_function_response_events
	if other == nil {
		return base
	}
	if base == nil {
		return other
	}
	if other.SkipSummarization {
		base.SkipSummarization = true
	}
	if other.TransferToAgent != "" {
		base.TransferToAgent = other.TransferToAgent
	}
	if other.Escalate {
		base.Escalate = true
	}
	if other.StateDelta != nil {
		base.StateDelta = deepMergeMap(base.StateDelta, other.StateDelta)
	}
	if other.ArtifactDelta != nil {
		base.ArtifactDelta = mergeArtifactDeltas(base.ArtifactDelta, other.ArtifactDelta)
	}
	if other.RequestedToolConfirmations != nil {
		if base.RequestedToolConfirmations == nil {
			base.RequestedToolConfirmations = make(map[string]toolconfirmation.ToolConfirmation)
		}
		maps.Copy(base.RequestedToolConfirmations, other.RequestedToolConfirmations)
	}
	return base
}

// mergeArtifactDeltas merges artifact deltas, preferring higher versions.
// This deliberately diverges from adk-python, which uses last-write-wins.
func mergeArtifactDeltas(dst, src map[string]int64) map[string]int64 {
	if dst == nil {
		return maps.Clone(src)
	}
	for key, value := range src {
		if dstVal, ok := dst[key]; ok {
			dst[key] = max(dstVal, value)
		} else {
			dst[key] = value
		}
	}
	return dst
}

// handleControlEventFlush flushes audio caches based on control events using configurable settings
func (f *Flow) handleControlEventFlush(ctx agent.InvocationContext, llmResponse *model.LLMResponse) []*session.Event {
	if llmResponse.Interrupted {
		events, err := f.AudioCacheManager.FlushCaches(ctx, false, true)
		if err != nil {
			// TODO: handle error
		}
		return events
	} else if llmResponse.TurnComplete {
		events, err := f.AudioCacheManager.FlushCaches(ctx, true, true)
		if err != nil {
			// TODO: handle error
		}
		return events
	}

	// TODO: Once generation_complete is surfaced on LlmResponse, we can flush
	// model audio here (flush_user_audio=False, flush_model_audio=True).
	return nil
}

func (f *Flow) getAuthorForEvent(ctx agent.InvocationContext, llmResponse *model.LLMResponse) string {
	if llmResponse != nil && llmResponse.Content != nil && llmResponse.Content.Role == "user" {
		return "user"
	}

	return ctx.Agent().Name()
}

// rebuildContents rebuilds req.Contents from the current session events.
// Called after a sub-agent returns so the parent resumes with full context.
func rebuildContents(ctx agent.InvocationContext, req *model.LLMRequest) error {
	llmAgent := asLLMAgent(ctx.Agent())
	if llmAgent == nil {
		return nil
	}
	fn := buildContentsDefault
	if llmAgent.internal().IncludeContents == "none" {
		fn = buildContentsCurrentTurnContextOnly
	}
	var events []*session.Event
	if ctx.Session() != nil {
		for e := range ctx.Session().Events().All() {
			events = append(events, e)
		}
	}
	contents, err := fn(ctx.Agent().Name(), ctx.Branch(), events)
	if err != nil {
		return err
	}
	req.Contents = contents
	return nil
}

func deepMergeMap(dst, src map[string]any) map[string]any {
	if dst == nil {
		dst = make(map[string]any)
	}
	for key, value := range src {
		if srcMap, ok := value.(map[string]any); ok {
			if dstMap, ok := dst[key].(map[string]any); ok {
				dst[key] = deepMergeMap(dstMap, srcMap)
				continue
			}
		}
		dst[key] = value
	}
	return dst
}

func pluginManagerFromContext(ctx context.Context) pluginManager {
	m, ok := ctx.Value(plugincontext.PluginManagerCtxKey).(pluginManager)
	if !ok {
		return nil
	}
	return m
}

type pluginManager interface {
	RunBeforeModelCallback(cctx agent.CallbackContext, llmRequest *model.LLMRequest) (*model.LLMResponse, error)
	RunAfterModelCallback(cctx agent.CallbackContext, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error)
	RunOnModelErrorCallback(ctx agent.CallbackContext, llmRequest *model.LLMRequest, llmResponseError error) (*model.LLMResponse, error)
	RunBeforeToolCallback(ctx tool.Context, t tool.Tool, args map[string]any) (map[string]any, error)
	RunAfterToolCallback(ctx tool.Context, t tool.Tool, args, result map[string]any, err error) (map[string]any, error)
	RunOnToolErrorCallback(ctx tool.Context, t tool.Tool, args map[string]any, err error) (map[string]any, error)
}
