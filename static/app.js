async function postJson(url, payload) {
  const resp = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify(payload || {})
  });
  return await resp.json();
}

async function getJson(url) {
  const resp = await fetch(url, {
    method: "GET"
  });
  return await resp.json();
}
