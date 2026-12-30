const STORAGE_KEYS = {
  BANK: 'athanor.rhymeBank.v1',
  SCRATCHPAD: 'athanor.scratchpad.v1',
};

function loadSavedBank() {
  try {
    const raw = localStorage.getItem(STORAGE_KEYS.BANK);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function loadSavedScratchpad() {
  try {
    return localStorage.getItem(STORAGE_KEYS.SCRATCHPAD) || '';
  } catch {
    return '';
  }
}

function athanorApp() {
  return {
    query: '',
    loading: false,
    total: 0,
    groups: {},
    selected: null,
    newTag: '',
    bank: loadSavedBank(),
    scratchpad: loadSavedScratchpad(),
    filters: {
      rhyme_with: '',
      assonance_with: '',
      stress_mask: '',
      meter_foot: '',
      dominant_texture: '',
      min_percussive: 0,
      group_by: 'vowel_skeleton',
    },

    init() {
      this.runSearch();
    },

    saveBank() {
      try {
        localStorage.setItem(STORAGE_KEYS.BANK, JSON.stringify(this.bank));
      } catch {
        // Ignore storage quota errors
      }
    },

    saveScratchpad(text) {
      this.scratchpad = text;
      try {
        localStorage.setItem(STORAGE_KEYS.SCRATCHPAD, text);
      } catch {
        // Ignore storage quota errors
      }
    },

    async runSearch() {
      this.loading = true;
      const params = new URLSearchParams();
      if (this.query.trim()) params.set('q', this.query.trim());
      if (this.filters.rhyme_with) params.set('rhyme_with', this.filters.rhyme_with);
      if (this.filters.assonance_with) params.set('assonance_with', this.filters.assonance_with);
      if (this.filters.stress_mask) params.set('stress_mask', this.filters.stress_mask);
      if (this.filters.meter_foot) params.set('meter_foot', this.filters.meter_foot);
      if (this.filters.dominant_texture) params.set('dominant_texture', this.filters.dominant_texture);
      if (Number(this.filters.min_percussive) > 0) params.set('min_percussive', this.filters.min_percussive);
      params.set('group_by', this.filters.group_by);

      try {
        const res = await fetch(`/api/v1/search?${params.toString()}`);
        const data = await res.json();
        this.total = data.total;
        this.groups = data.groups;
      } finally {
        this.loading = false;
      }
    },

    filterByTag(tag) {
      const token = `#${tag}`;
      if (!this.query.includes(token)) {
        this.query = `${this.query} ${token}`.trim();
        this.runSearch();
      }
    },

    inspectWord(entry) {
      this.selected = entry;
    },

    pinWord(word) {
      if (!this.bank.includes(word)) {
        this.bank.push(word);
        this.saveBank();
      }
    },

    unpinWord(word) {
      this.bank = this.bank.filter((w) => w !== word);
      this.saveBank();
    },

    clearBank() {
      this.bank = [];
      this.saveBank();
    },

    async addCustomTag() {
      if (!this.selected || !this.newTag.trim()) return;
      const cleanTag = this.newTag.replace(/^#/, '').trim();
      const res = await fetch(`/api/v1/lexemes/${encodeURIComponent(this.selected.word)}/associations`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ tag: cleanTag, weight: 0.9 }),
      });
      if (res.ok) {
        this.selected = await res.json();
        this.newTag = '';
        this.runSearch();
      }
    },

    resetFilters() {
      this.query = '';
      this.filters = {
        rhyme_with: '',
        assonance_with: '',
        stress_mask: '',
        meter_foot: '',
        dominant_texture: '',
        min_percussive: 0,
        group_by: 'vowel_skeleton',
      };
      this.runSearch();
    },
  };
}

