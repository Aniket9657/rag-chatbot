async function sendMessage() {
  const inputField = document.getElementById("user-input");
  const chatBox = document.getElementById("chat-box");
  const userMessage = inputField.value;

  if (!userMessage.trim()) return;

  chatBox.innerHTML += `<div class="user-msg">${userMessage}</div>`;
  inputField.value = "";

  const response = await fetch("http://127.0.0.1:8000/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: userMessage })
  });

  const data = await response.json();
  chatBox.innerHTML += `<div class="bot-msg">${data.answer}</div>`;
  chatBox.scrollTop = chatBox.scrollHeight;
}
