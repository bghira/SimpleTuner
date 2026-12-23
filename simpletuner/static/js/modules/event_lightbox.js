/**
 * Event Lightbox Module
 * Displays training event images, videos, and dataset previews.
 */

class EventLightbox {
    constructor() {
        this.lightboxElement = null;
        this.currentIndex = 0;
        this.items = [];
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

        // Close handlers
        closeBtn.addEventListener('click', () => this.close());
        backdrop.addEventListener('click', () => this.close());

        // Navigation handlers
        prevBtn.addEventListener('click', () => this.navigate(-1));
        nextBtn.addEventListener('click', () => this.navigate(1));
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

            if (event.key !== 'Escape' && event.target.closest?.('.event-lightbox-video')) {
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
        this.items = window.eventHandler.matchingEventItems.flatMap(item =>
            Array.from(item.querySelectorAll('.event-validation-preview'))
        );
        this.currentIndex = this.items.indexOf(current);
        // The dock evicts its oldest rows. Keep the displayed sample as the starting point.
        if (this.currentIndex === -1) {
            this.currentIndex = this.items.length;
            this.items.push(current);
        }
    }

    open(trigger) {
        if (trigger.matches('.event-validation-preview')) {
            this.refreshValidationItems(trigger);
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
        this.trigger?.focus();
        this.trigger = null;
    }

    onValidationAdded() {
        // A single preview has no enabled arrow to trigger a refresh.
        if (this.items.length === 1 && this.items[0].matches('.event-validation-preview')) {
            this.refreshValidationItems(this.items[0]);
            this.updateNavigation();
        }
    }

    navigate(direction) {
        const current = this.items[this.currentIndex];
        const next = this.currentIndex + direction;
        if ((next <= 0 || next >= this.items.length - 1) && current?.matches('.event-validation-preview')) {
            this.refreshValidationItems(current);
        }
        if (this.items.length <= 1) {
            this.updateNavigation();
            return;
        }

        this.currentIndex = (this.currentIndex + direction + this.items.length) % this.items.length;
        this.showMedia();
    }

    releasePreview() {
        if (!this.preview) return;
        if (this.preview.tagName === 'VIDEO') {
            this.preview.pause();
            this.preview.removeAttribute('src');
            this.preview.load();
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
