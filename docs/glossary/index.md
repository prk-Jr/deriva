# Glossary

Terms used in the course, in alphabetical order. Each entry gives a definition, an intuition, and, where relevant, the mathematical and programming meaning, plus the lesson that introduces it.

The glossary is split into five pages so that each loads quickly:

| Section | Terms |
| --- | --- |
| [A–C](/glossary/a-c) | 111 |
| [D–F](/glossary/d-f) | 69 |
| [G–M](/glossary/g-m) | 108 |
| [N–R](/glossary/n-r) | 88 |
| [S–Z](/glossary/s-z) | 143 |

<script setup>
// Links to a term on the former single glossary page (/glossary/#term) still
// arrive here. Find the section page that has the term and go there. This
// only runs when the address has a #term, and needs no list of terms.
import { onMounted } from 'vue'
import { withBase } from 'vitepress'

const SECTIONS = ['a-c', 'd-f', 'g-m', 'n-r', 's-z']

onMounted(async () => {
  const term = decodeURIComponent(window.location.hash.slice(1))
  if (!term) return
  for (const section of SECTIONS) {
    const response = await fetch(withBase(`/glossary/${section}.html`))
    if (response.ok && (await response.text()).includes(`id="${term}"`)) {
      window.location.replace(withBase(`/glossary/${section}#${term}`))
      return
    }
  }
})
</script>
