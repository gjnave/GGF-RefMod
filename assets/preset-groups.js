function groupPresets() {
    const wrap = element.querySelector('input[type="radio"]')?.closest('label')?.parentElement;
    if (!wrap) return;
    let previous = null;
    const headings = new Set();
    for (const label of wrap.querySelectorAll(':scope > label')) {
        const key = label.querySelector('input').value;
        const group = props.groups[key];
        if (group && group !== previous) {
            let heading = label.previousElementSibling;
            if (!heading?.classList.contains('preset-category') || heading.textContent !== group) {
                heading = document.createElement('h4');
                heading.className = 'preset-category';
                heading.textContent = group;
                label.before(heading);
            }
            headings.add(heading);
        }
        previous = group;
        if (key === 'turbo_draft' && !label.querySelector('.preset-note')) {
            const note = document.createElement('small');
            note.className = 'preset-note';
            note.textContent = 'Very fast. Multiple references may drift.';
            label.querySelector('span').append(note);
        }
    }
    for (const heading of wrap.querySelectorAll('.preset-category')) {
        if (!headings.has(heading)) heading.remove();
    }
}
new MutationObserver(groupPresets).observe(element,{childList:true,subtree:true});
groupPresets();
