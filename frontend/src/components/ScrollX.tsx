/**
 * A row that scrolls sideways when it does not fit, with a visible edge: the side that
 * has more to show fades out (data-more-start, data-more-end), so a cut-off tab or a
 * clipped column never looks like the end of the row.
 */
import { useEffect, useRef, type ComponentPropsWithoutRef, type ElementType } from "react";

function useScrollEdges<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const update = () => {
      const more = el.scrollWidth - el.clientWidth;
      el.toggleAttribute("data-more-start", more > 1 && el.scrollLeft > 1);
      el.toggleAttribute("data-more-end", more > 1 && el.scrollLeft < more - 1);
    };
    update();
    el.addEventListener("scroll", update, { passive: true });
    // its size, and its contents: a table that arrives later, fonts that load
    const sized = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(update);
    const watch = () => {
      sized?.disconnect();
      sized?.observe(el);
      for (const child of Array.from(el.children)) sized?.observe(child);
      update();
    };
    watch();
    const changed = typeof MutationObserver === "undefined" ? null : new MutationObserver(watch);
    changed?.observe(el, { childList: true, subtree: true });
    return () => {
      el.removeEventListener("scroll", update);
      sized?.disconnect();
      changed?.disconnect();
    };
  }, []);
  return ref;
}

type Props<E extends ElementType> = { as?: E } & ComponentPropsWithoutRef<E>;

export function ScrollX<E extends ElementType = "div">({ as, className, ...rest }: Props<E>) {
  const Tag = (as ?? "div") as ElementType;
  const ref = useScrollEdges<HTMLElement>();
  return <Tag ref={ref} className={className ? `wrap-x ${className}` : "wrap-x"} {...rest} />;
}
