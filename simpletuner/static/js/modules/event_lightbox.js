/**
 * Event Lightbox Module
 * Displays training event images, videos, and dataset previews.
 */

class EventLightbox {
    constructor() {
        this.lightboxElement = null;
        this.currentIndex = 0;
        this.items = [];
        this.steps = [];
        this.selectedOutput = null;
        this.trigger = null;
        this.previousOverflow = '';
        this.preview = null;
        this.previewRequest = 0;
        this.mediaSelector = '[data-lightbox="event-images"], [data-lightbox="event-videos"], [data-lightbox-src]';

        this.init();
    }

    init() {
        // Create lightbox element if it doesn't exist
        this.createLightbox();

        // Set up event delegation for preview triggers
        this.setupEventDelegation();

        // Set up keyboard navigation
        this.setupKeyboardNavigation();
    }

    createLightbox() {
        // Check if lightbox already exists
        if (document.getElementById('event-lightbox')) {
            this.lightboxElement = document.getElementById('event-lightbox');
            return;
        }

        // Create lightbox HTML structure
        const lightboxHTML = `
            <div id="event-lightbox" class="event-lightbox" role="dialog" aria-modal="true"
                 aria-labelledby="event-lightbox-title" style="display: none;">
                <div class="event-lightbox-backdrop"></div>
                <div class="event-lightbox-content">
                    <div class="event-lightbox-header">
                        <h4 class="event-lightbox-title" id="event-lightbox-title">Image</h4>
                        <button class="event-lightbox-close" aria-label="Close">&times;</button>
                    </div>
                    <div class="event-lightbox-image-container">
                        <div class="event-lightbox-loading">Loading...</div>
                    </div>
                    <div class="event-lightbox-controls">
                        <label class="event-lightbox-step" hidden>
                            <span></span>
                            <input type="range" min="0" step="1" aria-label="Training step">
                        </label>
                        <button class="event-lightbox-prev" aria-label="Previous image">‹</button>
                        <span class="event-lightbox-counter">1 / 1</span>
                        <button class="event-lightbox-next" aria-label="Next image">›</button>
                    </div>
                </div>
            </div>
        `;

        // Append to body
        document.body.insertAdjacentHTML('beforeend', lightboxHTML);
        this.lightboxElement = document.getElementById('event-lightbox');

        // Set up event listeners for lightbox controls
        this.setupLightboxControls();
    }

    setupLightboxControls() {
        const closeBtn = this.lightboxElement.querySelector('.event-lightbox-close');
        const backdrop = this.lightboxElement.querySelector('.event-lightbox-backdrop');
        const prevBtn = this.lightboxElement.querySelector('.event-lightbox-prev');
        const nextBtn = this.lightboxElement.querySelector('.event-lightbox-next');
        this.stepControl = this.lightboxElement.querySelector('.event-lightbox-step');
        this.stepSlider = this.stepControl.querySelector('input');

        // Close handlers
        closeBtn.addEventListener('click', () => this.close());
        backdrop.addEventListener('click', () => this.close());

        // Navigation handlers
        prevBtn.addEventListener('click', () => this.navigate(-1));
        nextBtn.addEventListener('click', () => this.navigate(1));
        this.stepSlider.addEventListener('input', () => this.selectStep(this.stepSlider.valueAsNumber));
    }

    setupEventDelegation() {
        document.addEventListener('click', (event) => {
            const target = event.target.closest(this.mediaSelector);
            if (target) {
                event.preventDefault();
                this.open(target);
            }
        });
    }

    setupKeyboardNavigation() {
        document.addEventListener('keydown', (event) => {
            if (!this.lightboxElement || this.lightboxElement.style.display === 'none') {
                return;
            }

            if (event.key !== 'Escape' && event.target.closest?.('.event-lightbox-video, .event-lightbox-step')) {
                return;
            }

            switch (event.key) {
                case 'Escape':
                    this.close();
                    break;
                case 'ArrowLeft':
                    this.navigate(-1);
                    break;
                case 'ArrowRight':
                    this.navigate(1);
                    break;
            }
        });
    }

    refreshValidationItems(current) {
        const currentRow = current.closest('.event-item');
        const { globalStep, jobId, workerId, validationId } = currentRow.dataset;
        const byStep = new Map([[globalStep, []]]);
        for (const row of window.eventHandler.matchingEventItems) {
            if (!row.classList.contains('event-item-validation-media')) continue;
            const step = row.dataset.globalStep;
            const matches = globalStep === undefined
                ? step === undefined
                : step !== undefined && row.dataset.jobId === jobId && row.dataset.workerId === workerId;
            if (!matches) continue;

            if (!byStep.has(step)) byStep.set(step, []);
            byStep.get(step).push(...row.querySelectorAll('.event-validation-preview'));
        }
        this.steps = globalStep === undefined ? [] : Array.from(byStep, ([step, items]) => ({
            step: Number(step), items,
        })).sort((a, b) => a.step - b.step);
        this.items = byStep.get(globalStep);
        this.currentIndex = this.items.indexOf(current);
        // A pruned sample can no longer be fetched. Stay in this run and prefer the next step.
        if (validationId && !currentRow.isConnected) {
            this.steps = this.steps.filter(group => group.items.length);
            if (!this.steps.length) return this.close();
            const next = this.steps.findIndex(group => group.step >= Number(globalStep));
            this.selectStep(next < 0 ? this.steps.length - 1 : next);
        } else if (this.currentIndex === -1) {
            // Locally filtered samples can still be viewed.
            this.currentIndex = this.items.length;
            this.items.push(current);
        }
        if (this.trigger && !this.trigger.isConnected) this.trigger = this.items[this.currentIndex];
    }

    selectStep(index) {
        this.items = this.steps[index].items;
        this.currentIndex = this.items.indexOf(this.selectedOutput);
        if (this.currentIndex === -1) {
            // Keep the preferred prompt and output even across steps that lack it.
            const { lightboxLabel, lightboxIndex, lightbox } = this.selectedOutput.dataset;
            this.currentIndex = Math.max(0, this.items.findIndex(({ dataset }) =>
                dataset.lightboxLabel === lightboxLabel && dataset.lightboxIndex === lightboxIndex &&
                dataset.lightbox === lightbox
            ));
        }
        this.showMedia();
    }

    open(trigger) {
        if (trigger.matches('.event-validation-preview')) {
            this.refreshValidationItems(trigger);
            this.selectedOutput = trigger;
        } else {
            const gallery = trigger.closest('[data-lightbox-gallery], .event-images');
            this.items = gallery ? Array.from(gallery.querySelectorAll(this.mediaSelector)) : [trigger];
            this.currentIndex = this.items.indexOf(trigger);
        }
        this.trigger = trigger;
        this.previousOverflow = document.body.style.overflow;

        this.lightboxElement.style.display = 'flex';
        document.body.style.overflow = 'hidden';
        this.showMedia();
        this.lightboxElement.querySelector('.event-lightbox-close').focus();
    }

    close() {
        this.previewRequest++;
        this.releasePreview();
        this.lightboxElement.style.display = 'none';
        document.body.style.overflow = this.previousOverflow;
        this.items = [];
        this.steps = [];
        this.selectedOutput = null;
        this.trigger?.focus();
        this.trigger = null;
    }

    onValidationChanged() {
        const current = this.items[this.currentIndex];
        if (current?.matches('.event-validation-preview')) {
            this.refreshValidationItems(current);
            if (this.items.length) this.updateNavigation();
        }
    }

    navigate(direction) {
        if (this.items.length <= 1) return;

        this.currentIndex = (this.currentIndex + direction + this.items.length) % this.items.length;
        if (this.steps.length) this.selectedOutput = this.items[this.currentIndex];
        this.showMedia();
    }

    releasePreview() {
        if (!this.preview) return;
        if (this.preview.tagName === 'VIDEO') {
            this.preview.pause();
            this.preview.removeAttribute('src');
            this.preview.load();
        } else if (!this.preview.complete) {
            // Removing the element alone leaves a pending image download in the queue.
            this.preview.removeAttribute('src');
        }
        this.preview.remove();
        this.preview = null;
    }

    showMedia() {
        const trigger = this.items[this.currentIndex];
        const thumbnail = trigger.querySelector('img, video') || trigger;
        const isVideo = thumbnail.tagName === 'VIDEO';
        const container = this.lightboxElement.querySelector('.event-lightbox-image-container');
        const loading = container.querySelector('.event-lightbox-loading');
        const request = ++this.previewRequest;

        this.releasePreview();
        loading.style.display = 'flex';
        loading.classList.remove('failed');
        loading.textContent = 'Loading...';

        const label = trigger.dataset.lightboxLabel || thumbnail.getAttribute('alt') || (isVideo ? 'Video' : 'Image');
        this.lightboxElement.querySelector('.event-lightbox-title').textContent = label;
        this.updateNavigation();

        const preview = document.createElement(isVideo ? 'video' : 'img');
        preview.className = isVideo ? 'event-lightbox-video' : 'event-lightbox-image';
        if (isVideo) {
            preview.controls = true;
            preview.playsInline = true;
            preview.loop = true;
            preview.setAttribute('aria-label', label);
        } else {
            preview.alt = label;
        }
        preview.addEventListener(isVideo ? 'loadedmetadata' : 'load', () => {
            if (request !== this.previewRequest) return;
            preview.classList.add('loaded');
            loading.style.display = 'none';
        });
        preview.addEventListener('error', () => {
            if (request !== this.previewRequest) return;
            loading.textContent = isVideo ? 'Failed to load video' : 'Failed to load image';
            loading.classList.add('failed');
        });
        this.preview = preview;
        container.prepend(preview);
        preview.src = trigger.dataset.lightboxSrc || thumbnail.currentSrc || thumbnail.src;
    }

    updateNavigation() {
        const counter = this.lightboxElement.querySelector('.event-lightbox-counter');
        counter.textContent = `${this.currentIndex + 1} / ${this.items.length}`;
        this.lightboxElement.querySelector('.event-lightbox-prev').disabled = this.items.length <= 1;
        this.lightboxElement.querySelector('.event-lightbox-next').disabled = this.items.length <= 1;
        this.stepControl.hidden = this.steps.length === 0;
        if (this.steps.length) {
            const index = this.steps.findIndex(group => group.items === this.items);
            const label = `Step ${this.steps[index].step.toLocaleString()}`;
            this.stepControl.querySelector('span').textContent = label;
            this.stepSlider.max = this.steps.length - 1;
            this.stepSlider.value = index;
            if (this.steps.length === 1 && document.activeElement === this.stepSlider) {
                this.lightboxElement.querySelector('.event-lightbox-close').focus();
            }
            this.stepSlider.disabled = this.steps.length === 1;
            this.stepSlider.setAttribute('aria-valuetext', label);
        }
    }

    /**
     * Initialize lightbox for images in a container (called by event-renderer)
     * This is a no-op since we use event delegation, but kept for compatibility
     */
    initializeImages(container) {
        // Event delegation handles all clicks, so no per-element setup needed
        // This method exists for compatibility with event-renderer.js
    }
}

// Initialize the event lightbox when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    window.eventLightbox = new EventLightbox();
    // Also expose the class for checking instanceof
    window.EventLightbox = EventLightbox;
});

// Export for potential use in other modules
if (typeof module !== 'undefined' && module.exports) {
    module.exports = EventLightbox;
}
