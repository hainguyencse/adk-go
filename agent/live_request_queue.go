package agent

import "google.golang.org/genai"

// LiveRequest is a request sent to a live agent.
type LiveRequest struct {
	Realtime *genai.LiveRealtimeInput
	Content  *genai.Content
	Close    bool
	// StateDelta, if set, is applied to the session state regardless of the
	// other fields, so it takes effect even when the request carries no content
	// or only a function response. A state change can update the live model's
	// system instruction and tools (see RunConfig.EnableLiveContextUpdates).
	StateDelta map[string]any
}

type LiveRequestQueue struct {
	ch chan LiveRequest
}

func NewLiveRequestQueue(buffer int) *LiveRequestQueue {
	return &LiveRequestQueue{ch: make(chan LiveRequest, buffer)}
}

func (q *LiveRequestQueue) SendRealtime(in *genai.LiveRealtimeInput) {
	q.ch <- LiveRequest{Realtime: in}
}

func (q *LiveRequestQueue) SendContent(c *genai.Content) {
	q.ch <- LiveRequest{Content: c}
}

// SendStateDelta applies delta to the session state without sending any
// input to the model.
func (q *LiveRequestQueue) SendStateDelta(delta map[string]any) {
	q.ch <- LiveRequest{StateDelta: delta}
}

// Send queues req as is, so a request can combine fields such as Content and
// StateDelta.
func (q *LiveRequestQueue) Send(req LiveRequest) {
	q.ch <- req
}

func (q *LiveRequestQueue) Close() {
	// safe close pattern: best effort
	select {
	case q.ch <- LiveRequest{Close: true}:
	default:
	}
	close(q.ch)
}

// Chan returns the underlying channel for consuming requests.
func (q *LiveRequestQueue) Chan() <-chan LiveRequest {
	return q.ch
}
