<script setup lang="ts">
/**
 * Lesson header showing which track a lesson belongs to, what it requires,
 * and where its companion lesson is. Data comes from the page frontmatter:
 *
 *   track: theory | implementation | research
 *   lesson: "Part I · Lesson 2"
 *   prerequisites: [{ text, link }]
 *   companions:    [{ text, link }]
 *   status: available | draft
 *
 * Status is lesson metadata written by the author. Completion is tracked
 * separately in the learner's browser.
 */
import { computed } from 'vue'
import { useData, withBase } from 'vitepress'
import { describeSize, type PageSize } from '../lib/page-size.ts'

interface LessonLink {
  text: string
  link: string
}

const { frontmatter } = useData()
const track = computed<'theory' | 'implementation' | 'research' | undefined>(() => frontmatter.value.track)
const prerequisites = computed<LessonLink[]>(() => frontmatter.value.prerequisites ?? [])
const companions = computed<LessonLink[]>(() => frontmatter.value.companions ?? [])
const size = computed(() => {
  const measured = frontmatter.value.size as PageSize | undefined
  return measured ? describeSize(measured) : ''
})
const trackLabel = computed(() =>
  track.value === 'theory' ? 'Theory track'
    : track.value === 'implementation' ? 'Implementation track'
    : track.value === 'research' ? 'Research track'
    : '',
)
</script>

<template>
  <aside v-if="track" class="lesson-meta" :class="`lesson-meta--${track}`" aria-label="Lesson details">
    <div class="lesson-meta__top">
      <span class="lesson-meta__track">{{ trackLabel }}</span>
      <span v-if="frontmatter.lesson" class="lesson-meta__lesson">{{ frontmatter.lesson }}</span>
    </div>
    <dl>
      <div>
        <dt>Prerequisites</dt>
        <dd>
          <template v-if="prerequisites.length">
            <a v-for="(p, i) in prerequisites" :key="p.link" :href="withBase(p.link)"
              >{{ p.text }}<span v-if="i < prerequisites.length - 1">, </span></a
            >
          </template>
          <span v-else>None. This is a starting point.</span>
        </dd>
      </div>
      <div v-if="size">
        <dt>Size</dt>
        <dd>{{ size }}</dd>
      </div>
      <div v-if="companions.length">
        <dt>Companions</dt>
        <dd>
          <a v-for="(c, i) in companions" :key="c.link" :href="withBase(c.link)"
            >{{ c.text }}<span v-if="i < companions.length - 1">, </span></a
          >
        </dd>
      </div>
    </dl>
  </aside>
</template>

<style scoped>
.lesson-meta {
  margin: 1rem 0 1.5rem;
  padding: 0.85rem 1rem;
  border-left: 4px solid var(--accent);
  border-radius: 0 8px 8px 0;
  background: var(--accent-soft);
  font-size: 0.9rem;
}
.lesson-meta--theory {
  --accent: var(--deriva-theory);
  --accent-soft: var(--deriva-theory-soft);
}
.lesson-meta--implementation {
  --accent: var(--deriva-implementation);
  --accent-soft: var(--deriva-implementation-soft);
}
.lesson-meta--research {
  --accent: var(--vp-c-brand-1);
  --accent-soft: var(--vp-c-brand-soft);
}
.lesson-meta__top {
  display: flex;
  flex-wrap: wrap;
  gap: 0.75rem;
  align-items: baseline;
  margin-bottom: 0.4rem;
}
.lesson-meta__track {
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-size: 0.75rem;
  color: var(--accent);
}
.lesson-meta__lesson {
  color: var(--vp-c-text-1);
}
.lesson-meta dl {
  margin: 0;
  display: grid;
  gap: 0.3rem;
}
.lesson-meta dt {
  display: inline;
  font-weight: 600;
}
.lesson-meta dt::after {
  content: ': ';
}
.lesson-meta dd {
  display: inline;
  margin: 0;
}
</style>
