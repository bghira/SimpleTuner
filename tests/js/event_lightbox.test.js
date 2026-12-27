const EventLightbox = require('../../simpletuner/static/js/modules/event_lightbox.js');

test('scrubbing validation steps cancels pending originals and ignores their late events', () => {
    document.body.innerHTML = '<div id="eventList"></div>';
    const list = document.getElementById('eventList');
    window.sseManager = { addEventListener: jest.fn() };
    window.eventHandler = {
        wasCleared: () => false,
        queueReplayedEvent: row => list.prepend(row),
        matchingEventItems: list.children,
    };
    require('../../simpletuner/static/js/modules/event-renderer.js');
    for (const step of [120, 0, 7]) {
        window.EventRenderer.renderEvent('validation', {
            message: 'Validation: Lake', globalStep: step, replay: true, images: [`/samples/${step}.png`],
        });
    }

    const lightbox = new EventLightbox();
    lightbox.open(list.querySelector('button'));
    const first = lightbox.preview;
    expect(first.getAttribute('src')).toBe('/samples/7.png');
    expect(lightbox.stepSlider.value).toBe('1');
    lightbox.selectStep(0);
    const second = lightbox.preview;
    expect(second.getAttribute('src')).toBe('/samples/0.png');
    lightbox.selectStep(2);
    expect(lightbox.preview.getAttribute('src')).toBe('/samples/120.png');
    expect(first.hasAttribute('src')).toBe(false);
    expect(second.hasAttribute('src')).toBe(false);

    const loading = document.querySelector('.event-lightbox-loading');
    first.dispatchEvent(new Event('load'));
    second.dispatchEvent(new Event('error'));
    expect(loading.style.display).toBe('flex');
    expect(loading.classList.contains('failed')).toBe(false);
    lightbox.preview.dispatchEvent(new Event('load'));
    expect(loading.style.display).toBe('none');
    lightbox.close();
});
