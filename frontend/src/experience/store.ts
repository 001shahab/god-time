// The state behind the living layer of a model page: the guide, the line that
// says what just changed, pinned results and the guided tour.
//
// It is a small store outside React, so that a moving slider does not redraw
// the whole page. Components read the slice they need with useSyncExternalStore.

import { TOURS, type Beat } from './story';
import { pageContext, type Focus } from './context';

export type Mode = 'explain' | 'why' | 'change' | 'simpler' | 'deeper' | 'ask' | 'book';

export interface BookSource {
  section: string;
  heading: string;
  page: number;
}

export interface Turn {
  id: number;
  role: 'user' | 'assistant';
  text: string;
  /** The assistant is still writing. */
  streaming?: boolean;
  error?: string;
  sources?: BookSource[];
}

export interface Change {
  label: string;
  from: string;
  to: string;
}

export interface Toast {
  id: number;
  control: string;
  value: string;
  changes: Change[];
  more: number;
}

export interface GuideStatus {
  available: boolean;
  book: boolean;
  label: string;
}

export interface TourState {
  index: number;
  playing: boolean;
  beats: Beat[];
}

export interface ExperienceState {
  status: GuideStatus;
  guideOpen: boolean;
  focus: Focus | null;
  thread: Turn[];
  busy: boolean;
  toast: Toast | null;
  pinned: ReadonlyMap<string, string> | null;
  tour: TourState | null;
}

const OFF: GuideStatus = {
  available: false,
  book: false,
  label: 'AI explanation. Numbers come from the model above.',
};

let statusRequest: Promise<GuideStatus> | null = null;

/** Ask the server once whether the guide can answer here. */
export function loadStatus(): Promise<GuideStatus> {
  if (!statusRequest) {
    statusRequest = fetch('/api/guide/status')
      .then((response) => (response.ok ? response.json() : OFF))
      .then((data: Partial<GuideStatus>) => ({ ...OFF, ...data }))
      .catch(() => OFF);
  }
  return statusRequest;
}

const SETTLE_MS = 900;
const CONTROL_WINDOW_MS = 15000;
const MAX_QUESTION = 500;

export class ExperienceStore {
  readonly slug: string;
  state: ExperienceState = {
    status: OFF,
    guideOpen: false,
    focus: null,
    thread: [],
    busy: false,
    toast: null,
    pinned: null,
    tour: null,
  };

  private listeners = new Set<() => void>();
  private nextId = 1;
  private abort: AbortController | null = null;
  private seen = new Map<string, string>();
  private burst = new Map<string, Change & { big: boolean; order: number }>();
  private lastControl: { label: string; value: string; at: number } | null = null;
  private settle: number | null = null;
  private alive = true;

  constructor(slug: string) {
    this.slug = slug;
    void loadStatus().then((status) => {
      if (this.alive) this.patch({ status });
    });
  }

  dispose() {
    this.alive = false;
    this.abort?.abort();
    if (this.settle !== null) window.clearTimeout(this.settle);
    this.listeners.clear();
  }

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  private patch(part: Partial<ExperienceState>) {
    this.state = { ...this.state, ...part };
    this.listeners.forEach((listener) => listener());
  }

  // ---- What just changed -----------------------------------------------------

  /** A control tells the store that the reader has just set it. */
  reportControl(label: string, value: string) {
    this.lastControl = { label, value, at: Date.now() };
    if (this.burst.size > 0) this.armSettle();
  }

  /** A result tells the store its current value. A new value counts as a change. */
  reportStat(key: string, label: string, value: string, big: boolean) {
    if (!value || value === '...' || value === '\u2026') return;
    const before = this.seen.get(key);
    this.seen.set(key, value);
    if (before === undefined || before === value) return;
    const open = this.burst.get(key);
    if (open) {
      open.to = value;
      if (open.from === value) this.burst.delete(key);
    } else {
      this.burst.set(key, { label, from: before, to: value, big, order: this.burst.size });
    }
    this.armSettle();
  }

  private armSettle() {
    if (this.settle !== null) window.clearTimeout(this.settle);
    this.settle = window.setTimeout(() => this.announce(), SETTLE_MS);
  }

  private announce() {
    this.settle = null;
    const changes = [...this.burst.values()].sort(
      (a, b) => Number(b.big) - Number(a.big) || a.order - b.order,
    );
    this.burst.clear();
    const control = this.lastControl;
    if (!control || Date.now() - control.at > CONTROL_WINDOW_MS) return;
    if (changes.length === 0 || this.state.tour) return;
    this.patch({
      toast: {
        id: this.nextId++,
        control: control.label,
        value: control.value,
        changes: changes.slice(0, 2).map(({ label, from, to }) => ({ label, from, to })),
        more: Math.max(0, changes.length - 2),
      },
    });
  }

  dismissToast() {
    if (this.state.toast) this.patch({ toast: null });
  }

  /** Open the guide on the change that the toast describes. */
  explainToast() {
    const toast = this.state.toast;
    if (!toast) return;
    const moved = toast.changes.map((c) => `${c.label} went from ${c.from} to ${c.to}`).join('. ');
    const question = `I set ${toast.control} to ${toast.value}. ${moved}. Why?`;
    this.patch({ toast: null });
    this.ask('change', { kind: 'page', title: `${toast.control}: ${toast.value}`, text: '' }, question);
  }

  // ---- Pinned results --------------------------------------------------------

  togglePin() {
    this.patch({ pinned: this.state.pinned ? null : new Map(this.seen) });
  }

  // ---- The guide -------------------------------------------------------------

  openGuide() {
    this.patch({ guideOpen: true });
  }

  closeGuide() {
    this.abort?.abort();
    this.patch({ guideOpen: false, busy: false, thread: this.finish(this.state.thread) });
  }

  private finish(thread: Turn[]): Turn[] {
    return thread.map((turn) => (turn.streaming ? { ...turn, streaming: false } : turn));
  }

  /** Ask the guide about one part of the page, or with a typed question. */
  ask(mode: Mode, focus?: Focus, question = '') {
    const about = focus ?? this.state.focus ?? { kind: 'page' as const, title: '', text: '' };
    const typed = question.trim().slice(0, MAX_QUESTION);
    const shown: Record<Mode, string> = {
      explain: about.title ? `Explain: ${about.title}` : 'Explain this page',
      why: `Why this number? ${about.title}`,
      change: typed,
      simpler: 'Say it more simply',
      deeper: 'Go deeper',
      ask: typed,
      book: 'Where is this in the book?',
    };
    this.abort?.abort();
    const controller = new AbortController();
    this.abort = controller;
    const history = this.finish(this.state.thread)
      .filter((turn) => turn.text && !turn.error)
      .slice(-6)
      .map((turn) => ({ role: turn.role, text: turn.text.slice(0, 1500) }));
    const user: Turn = { id: this.nextId++, role: 'user', text: shown[mode] };
    const answer: Turn = { id: this.nextId++, role: 'assistant', text: '', streaming: true };
    this.patch({
      guideOpen: true,
      focus: about,
      busy: true,
      toast: null,
      thread: [...this.finish(this.state.thread), user, answer],
    });
    const body = {
      module: this.slug,
      mode,
      kind: about.kind,
      title: about.title,
      focus: about.text,
      question: mode === 'ask' || mode === 'change' ? typed : '',
      history,
      ...pageContext(about),
    };
    void this.stream(body, answer.id, controller);
  }

  private update(id: number, change: (turn: Turn) => Turn) {
    this.patch({ thread: this.state.thread.map((turn) => (turn.id === id ? change(turn) : turn)) });
  }

  private async stream(body: unknown, id: number, controller: AbortController) {
    const fail = (message: string) => {
      if (controller.signal.aborted) return;
      this.update(id, (turn) => ({ ...turn, streaming: false, error: message }));
      this.patch({ busy: false });
    };
    try {
      const response = await fetch('/api/guide/explain', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal: controller.signal,
      });
      if (!response.ok || !response.body) {
        let message = 'The guide could not answer just now.';
        try {
          const data = (await response.json()) as { error?: string };
          if (data.error) message = data.error;
        } catch {
          // Keep the plain message.
        }
        fail(message);
        return;
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let rest = '';
      let finished = false;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        rest += decoder.decode(value, { stream: true });
        const lines = rest.split('\n');
        rest = lines.pop() ?? '';
        for (const line of lines) {
          if (!line.trim()) continue;
          const event = JSON.parse(line) as {
            type: string;
            text?: string;
            message?: string;
            sources?: BookSource[];
          };
          if (event.type === 'meta') {
            this.update(id, (turn) => ({ ...turn, sources: event.sources ?? [] }));
          } else if (event.type === 'delta' && event.text) {
            const piece = event.text;
            this.update(id, (turn) => ({ ...turn, text: turn.text + piece }));
          } else if (event.type === 'error') {
            fail(event.message ?? 'The guide could not answer just now.');
            return;
          } else if (event.type === 'done') {
            finished = true;
          }
        }
      }
      if (controller.signal.aborted) return;
      if (!finished) {
        fail('The answer was cut short. Please try again.');
        return;
      }
      this.update(id, (turn) => ({ ...turn, streaming: false }));
      this.patch({ busy: false });
    } catch {
      fail('The guide could not be reached. Please check your connection.');
    }
  }

  // ---- The guided tour -------------------------------------------------------

  get beats(): Beat[] {
    return TOURS[this.slug] ?? [];
  }

  startTour() {
    const beats = this.beats;
    if (beats.length === 0) return;
    this.patch({ tour: { index: 0, playing: true, beats }, toast: null, guideOpen: false });
  }

  goTour(index: number) {
    const tour = this.state.tour;
    if (!tour) return;
    if (index < 0) return;
    if (index >= tour.beats.length) {
      this.endTour();
      return;
    }
    this.patch({ tour: { ...tour, index } });
  }

  playTour(playing: boolean) {
    const tour = this.state.tour;
    if (tour) this.patch({ tour: { ...tour, playing } });
  }

  endTour() {
    if (this.state.tour) this.patch({ tour: null });
  }
}
