const canvas = document.getElementById('imageCanvas');
const ctx = canvas.getContext('2d');
const input = document.getElementById('imageInput');
const folderInput = document.getElementById('folderInput');
const uploadBtn = document.getElementById('uploadBtn');
const folderBtn = document.getElementById('folderBtn');
const cameraBtn = document.getElementById('cameraBtn');
const faceList = document.getElementById('faceList');
const saveBtn = document.getElementById('saveBtn');

// Camera Elements
const cameraModal = document.getElementById('cameraModal');
const cameraVideo = document.getElementById('cameraVideo');
const captureBtn = document.getElementById('captureBtn');
const closeCameraBtn = document.getElementById('closeCameraBtn');

// State
let currentImage = null; // Image Object
let isDrawing = false;
let startX, startY;
let currentRect = null;
let rois = []; // List of {x, y, w, h, label}
let currentImageFilename = "";
let imageQueue = [];
let cameraStream = null;

// Event Listeners
// Event Listeners

document.addEventListener('DOMContentLoaded', () => {
    updateSuggestions();
});

// 1. Single Image Upload
uploadBtn.addEventListener('click', () => input.click());
input.addEventListener('change', () => {
    if (input.files[0]) handleFileUpload(input.files[0]);
});

// 2. Folder Upload
folderBtn.addEventListener('click', () => folderInput.click());
folderInput.addEventListener('change', () => {
    const files = Array.from(folderInput.files).filter(f => f.type.startsWith('image/'));
    if (files.length === 0) return alert("No images found in folder");

    // Sort files by name to have a consistent order
    files.sort((a, b) => a.name.localeCompare(b.name));

    imageQueue = files;
    alert(`Queued ${files.length} images.`);
    processNextImage();
});

// 3. Camera Capture
cameraBtn.addEventListener('click', openCamera);
closeCameraBtn.addEventListener('click', closeCamera);
captureBtn.addEventListener('click', capturePhoto);

function handleFileUpload(file) {
    const formData = new FormData();
    formData.append('image', file);

    fetch('/upload', {
        method: 'POST',
        body: formData
    })
        .then(res => res.json())
        .then(data => {
            if (data.path) {
                loadImage(data.path);
                currentImageFilename = data.filename;
                rois = []; // Reset ROIs for new image

                // Auto-Detect Faces
                fetch('/api/detect_faces', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ image_filename: data.filename })
                })
                    .then(res => res.json())
                    .then(detections => {
                        rois = detections;
                        updateFaceList();
                        draw();
                    })
                    .catch(err => console.error("Auto-detect failed", err));

                updateFaceList();

                // UI Cleanup
                saveBtn.disabled = true;
                document.getElementById('nextBtn').style.display = 'none';
                document.getElementById('uploadBtn').style.display = 'none'; // Hide initial buttons
                folderBtn.style.display = 'none';
                cameraBtn.style.display = 'none';
            }
        })
        .catch(err => console.error(err));
}

function processNextImage() {
    if (imageQueue.length > 0) {
        const file = imageQueue.shift();
        handleFileUpload(file);
    } else {
        alert("All images processed!");
        resetUI();
    }
}

// Camera Functions
function openCamera() {
    cameraModal.classList.remove('hidden');
    navigator.mediaDevices.getUserMedia({ video: true })
        .then(stream => {
            cameraStream = stream;
            cameraVideo.srcObject = stream;
        })
        .catch(err => {
            console.error("Camera Error:", err);
            alert("Could not access camera");
            cameraModal.classList.add('hidden');
        });
}

function closeCamera() {
    cameraModal.classList.add('hidden');
    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
    }
}

function capturePhoto() {
    const w = cameraVideo.videoWidth;
    const h = cameraVideo.videoHeight;
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(cameraVideo, 0, 0, w, h);

    canvas.toBlob(blob => {
        const file = new File([blob], "capture_" + Date.now() + ".jpg", { type: "image/jpeg" });
        closeCamera();
        handleFileUpload(file);
    }, 'image/jpeg');
}

function loadImage(src) {
    const img = new Image();
    img.onload = () => {
        currentImage = img;
        resizeCanvas();
        draw();
    };
    img.src = src;
}

function resizeCanvas() {
    if (!currentImage) return;
    // Simple fit logic: Just set canvas to image size.
    // CSS 'overflow: auto' handles scrolling if it's big.
    canvas.width = currentImage.width;
    canvas.height = currentImage.height;
    draw();
}

function draw() {
    if (!currentImage) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(currentImage, 0, 0);

    // Draw existing ROIs
    rois.forEach(roi => {
        ctx.strokeStyle = '#4a90e2';
        ctx.lineWidth = 3;
        ctx.strokeRect(roi.x, roi.y, roi.w, roi.h);

        ctx.fillStyle = '#4a90e2';
        ctx.font = '16px Arial';
        ctx.fillText(roi.label || 'Unknown', roi.x, roi.y - 5);
    });

    // Draw current dragging rect
    if (currentRect) {
        ctx.strokeStyle = '#ff0000'; // Red for active drawing
        ctx.lineWidth = 2;
        ctx.strokeRect(currentRect.x, currentRect.y, currentRect.w, currentRect.h);
    }
}

// Mouse Events for ROI Drawing (Simple 1:1)
canvas.addEventListener('mousedown', (e) => {
    if (!currentImage) return;
    const rect = canvas.getBoundingClientRect();
    startX = e.clientX - rect.left;
    startY = e.clientY - rect.top;
    isDrawing = true;
});

canvas.addEventListener('mousemove', (e) => {
    if (!isDrawing) return;
    const rect = canvas.getBoundingClientRect();
    const currentX = e.clientX - rect.left;
    const currentY = e.clientY - rect.top;

    currentRect = {
        x: startX,
        y: startY,
        w: currentX - startX,
        h: currentY - startY
    };
    draw();
});

canvas.addEventListener('mouseup', () => {
    if (!isDrawing) return;
    isDrawing = false;

    // Normalize logic
    if (currentRect) {
        let x = currentRect.x;
        let y = currentRect.y;
        let w = currentRect.w;
        let h = currentRect.h;

        if (w < 0) { x += w; w = Math.abs(w); }
        if (h < 0) { y += h; h = Math.abs(h); }

        // Ignore tiny boxes
        if (w > 10 && h > 10) {
            promptForLabel(x, y, w, h);
        }
    }
    currentRect = null;
    draw();
});

// Modal Logic
const modal = document.getElementById('labelModal');
const nameInput = document.getElementById('personNameInput');
const confirmBtn = document.getElementById('confirmLabelBtn');
const cancelBtn = document.getElementById('cancelLabelBtn');
const modalCrop = document.getElementById('modalCrop');

let pendingROI = null;
let editingIndex = null; // Track if we are editing an existing ROI

function promptForLabel(x, y, w, h, index = null) {
    pendingROI = { x, y, w, h };
    editingIndex = index;

    modal.classList.remove('hidden');
    nameInput.value = (index !== null) ? rois[index].label : '';
    nameInput.focus();

    // Show preview crop
    modalCrop.innerHTML = '';
    const cropCanvas = document.createElement('canvas');
    cropCanvas.width = w;
    cropCanvas.height = h;
    const cropCtx = cropCanvas.getContext('2d');
    cropCtx.drawImage(currentImage, x, y, w, h, 0, 0, w, h);
    modalCrop.appendChild(cropCanvas);

    // Auto-Suggest
    if (currentImageFilename) {
        nameInput.placeholder = "Identifying...";

        fetch('/api/predict_face', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                image_filename: currentImageFilename,
                roi: { x, y, w, h }
            })
        })
            .then(res => res.json())
            .then(data => {
                if (data.name) {
                    nameInput.value = data.name;
                    nameInput.placeholder = "Enter Name (e.g. Alice)";
                } else {
                    nameInput.placeholder = "Unknown Face. Enter Name.";
                }
            })
            .catch(err => console.error(err));
    }
}

confirmBtn.addEventListener('click', () => {
    const name = nameInput.value.trim();
    if (name && pendingROI) {
        if (editingIndex !== null) {
            // Update existing
            rois[editingIndex].label = name;
            rois[editingIndex].x = pendingROI.x; // In case we allow resizing later, but good practice
            rois[editingIndex].y = pendingROI.y;
            rois[editingIndex].w = pendingROI.w;
            rois[editingIndex].h = pendingROI.h;
        } else {
            // Add new
            rois.push({ ...pendingROI, label: name });
        }
        updateFaceList();
        draw();
    }
    closeModal();
});

cancelBtn.addEventListener('click', closeModal);

function closeModal() {
    modal.classList.add('hidden');
    pendingROI = null;
    editingIndex = null;
    draw();
}

function updateFaceList() {
    faceList.innerHTML = '';
    rois.forEach((roi, index) => {
        const li = document.createElement('li');

        const span = document.createElement('span');
        span.textContent = `${roi.label} (${Math.round(roi.w)}x${Math.round(roi.h)})`;
        li.appendChild(span);

        // API: Edit Button
        const editBtn = document.createElement('button');
        editBtn.textContent = 'Edit';
        editBtn.style.marginLeft = '10px';
        editBtn.style.background = '#f39c12';
        editBtn.style.padding = '2px 8px';
        editBtn.style.fontSize = '12px';
        editBtn.onclick = () => {
            promptForLabel(roi.x, roi.y, roi.w, roi.h, index);
        };
        li.appendChild(editBtn);

        // Delete Button (Remove Annotation)
        const delBtn = document.createElement('button');
        delBtn.textContent = 'X';
        delBtn.style.marginLeft = '5px';
        delBtn.style.background = '#e74c3c';
        delBtn.style.padding = '2px 8px';
        delBtn.style.fontSize = '12px';
        delBtn.onclick = () => {
            rois.splice(index, 1);
            draw();
            updateFaceList();
        };
        li.appendChild(delBtn);

        faceList.appendChild(li);
    });
    saveBtn.disabled = rois.length === 0;
}

// Save to Backend
saveBtn.addEventListener('click', () => {
    if (!currentImageFilename || rois.length === 0) return;

    fetch('/api/save_roi', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            image_filename: currentImageFilename,
            rois: rois
        })
    })
        .then(res => res.json())
        .then(data => {
            alert("Annotations saved!");
            updateSuggestions(); // Refresh list in case of new names
            // Enable Next
            document.getElementById('nextBtn').style.display = 'inline-block';
            saveBtn.disabled = true;
        })
        .catch(err => alert("Error saving"));
});

// Next Button Logic
const nextBtn = document.getElementById('nextBtn');
nextBtn.addEventListener('click', () => {
    if (imageQueue.length > 0) {
        processNextImage();
    } else {
        resetUI();
    }
});

function resetUI() {
    // Reset State
    currentImage = null;
    currentImageFilename = "";
    rois = [];
    input.value = '';
    folderInput.value = '';
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    faceList.innerHTML = '';

    // Show Buttons
    nextBtn.style.display = 'none';
    uploadBtn.style.display = 'inline-block';
    folderBtn.style.display = 'inline-block';
    cameraBtn.style.display = 'inline-block';
    saveBtn.disabled = true;
}

function updateSuggestions() {
    fetch('/api/people')
        .then(res => res.json())
        .then(data => {
            const datalist = document.getElementById('nameSuggestions');
            datalist.innerHTML = '';
            data.forEach(person => {
                const option = document.createElement('option');
                option.value = person.Name;
                datalist.appendChild(option);
            });
        })
        .catch(err => console.error("Failed to load suggestions", err));
}
