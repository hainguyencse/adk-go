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

// Package model defines the interfaces and data structures for interacting with LLMs.
package model

import (
	"context"
	"errors"
	"iter"

	"google.golang.org/genai"
)

// ErrLiveContextUpdateUnsupported is returned by
// LiveContextUpdater.SendContextUpdate when the connected model cannot change
// its system instruction or tools in place.
var ErrLiveContextUpdateUnsupported = errors.New("live context update is not supported by this model")

// LLM provides the access to the underlying LLM.
type LLM interface {
	Name() string
	GenerateContent(ctx context.Context, req *LLMRequest, stream bool) iter.Seq2[*LLMResponse, error]
	Connect(ctx context.Context, req *LLMRequest) (LiveConnection, error)
}

// GenerateContentConfigValidator is an optional capability for models that can
// check agent generation settings before a request is built. Models must still
// validate the final request, which ADK processors and callbacks may change.
type GenerateContentConfigValidator interface {
	ValidateGenerateContentConfig(cfg *genai.GenerateContentConfig) error
}

// LLMRequest is the raw LLM request.
type LLMRequest struct {
	Model             string
	Contents          []*genai.Content
	Config            *genai.GenerateContentConfig
	LiveConnectConfig *genai.LiveConnectConfig

	Tools map[string]any `json:"-"`
}

// LLMResponse is the raw LLM response.
// It provides the first candidate response from the model if available.
type LLMResponse struct {
	Content           *genai.Content
	CitationMetadata  *genai.CitationMetadata
	GroundingMetadata *genai.GroundingMetadata
	UsageMetadata     *genai.GenerateContentResponseUsageMetadata
	CustomMetadata    map[string]any
	LogprobsResult    *genai.LogprobsResult
	ModelVersion      string
	// Partial indicates whether the content is part of a unfinished content stream.
	// Only used for streaming mode and when the content is plain text.
	// The Runner fully processes only the final non-partial event, partial
	// events are simply forwarded downstream (eg. to UI for display).
	Partial bool
	// Indicates whether the response from the model is complete.
	// Only used for streaming mode.
	TurnComplete bool
	// Flag indicating that LLM was interrupted when generating the content.
	// Usually it is due to user interruption during a bidi streaming.
	Interrupted  bool
	ErrorCode    string
	ErrorMessage string
	FinishReason genai.FinishReason
	AvgLogprobs  float64

	LiveSessionResumptionUpdate *genai.LiveServerSessionResumptionUpdate

	// Audio transcription of user input (from Gemini Live API).
	InputTranscription *genai.Transcription
	// Audio transcription of model output (from Gemini Live API).
	OutputTranscription *genai.Transcription
	LiveGoAway          *genai.LiveServerGoAway
}

// LiveRequest is the request to be sent to the model in the live stream.
type LiveRequest struct {
	Content       *genai.Content
	RealtimeInput *genai.LiveRealtimeInput
	ToolResponse  *genai.LiveToolResponseInput
	ActivityStart *genai.ActivityStart
	ActivityEnd   *genai.ActivityEnd
	Close         bool
}

// LiveConnection represents a bidirectional streaming connection to the LLM.
type LiveConnection interface {
	SendHistory(contents []*genai.Content) error
	SendContent(content *genai.Content) error
	SendRealtime(input *genai.LiveRealtimeInput) error
	Receive(ctx context.Context) (<-chan *LLMResponse, <-chan error)
	Close() error
}

// LiveContextUpdater is an optional capability of a LiveConnection that can
// replace the system instruction or tools of the open connection.
//
// A nil SystemInstruction keeps the current instruction; a nil Tools keeps the
// current tools. A non-nil Tools replaces them, even with an empty list.
// Implementations return ErrLiveContextUpdateUnsupported when the connected
// model cannot take the update.
type LiveContextUpdater interface {
	SendContextUpdate(update genai.LiveClientContextUpdate) error
}
